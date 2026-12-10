

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from kreda._compat import project_path

from kreda.rl.io import write_json


def build_plan(code, project, assets, stage, python, conda):
    code, project, assets, stage = map(Path, (code, project, assets, stage))
    config = project_path(project, 'configs/kreda/galaxy.yaml')
    round_root = project / "artifacts/grade/round1-reuse"
    reward = round_root / "scorer-tuning-v1/runs/baseline32/seed0"
    checkpoint = project / "artifacts/bootstrap/seed0/checkpoints/final.zip"
    kreda = [str(python), str(project_path(code, 'scripts/kreda_rl.py'))]
    baseline = [str(python), str(project_path(code, 'scripts/kreda_baselines.py'))]
    bootstrap = stage / "runtime-python311"
    runtime = stage / "runtime-atena"
    tasks = []

    def add(name, cpus, command, depends=()):
        tasks.append(
            {
                "name": name,
                "cpus": cpus,
                "depends": list(depends),
                "command": [str(v) for v in command],
            }
        )

    add(
        "phi",
        2,
        [
            *kreda,
            "fit-potential",
            "--pools",
            round_root / "preference-dataset-final/pool",
            "--reward",
            reward,
            "--epochs",
            100,
            "--seed",
            0,
            "--threads",
            2,
            "--skip-test",
            "--progress",
            "--output",
            stage / "potential",
        ],
    )
    for name, mode, dependencies in (
        ("terminal", "terminal", ()),
        ("grade", "potential", ("phi", "terminal")),
    ):
        add(
            name,
            18,
            [
                *kreda,
                "train-policy",
                "--config",
                config,
                "--reward",
                reward,
                "--mode",
                mode,
                *(["--potential", stage / "potential"] if mode == "potential" else []),
                "--initial-checkpoint",
                checkpoint,
                "--seed",
                0,
                "--workers",
                16,
                "--backend",
                "dummy",
                "--rollout-steps",
                256,
                "--batch-size",
                512,
                "--timesteps",
                102400,
                "--threads",
                1,
                "--output",
                stage / "policies" / name,
            ],
            dependencies,
        )
    add(
        "dora",
        1,
        [
            *baseline,
            "train-dora",
            "--config",
            config,
            "--targets",
            assets / "dora-targets-official-seed0",
            "--seed",
            0,
            "--workers",
            1,
            "--timesteps",
            204800,
            "--output",
            stage / "policies/dora",
        ],
    )
    add(
        "python311",
        2,
        [
            conda,
            "create",
            "--yes",
            "--prefix",
            bootstrap,
            "--override-channels",
            "--channel",
            "conda-forge",
            "python=3.11",
            "pip",
        ],
    )
    add(
        "atena-runtime",
        2,
        [
            bootstrap / "bin/python",
            project_path(code, 'scripts/kreda_baselines.py'),
            "prepare-atena-runtime",
            "--output",
            runtime,
        ],
        ["python311"],
    )
    add(
        "atena",
        1,
        [
            *baseline,
            "train-atena",
            "--config",
            config,
            "--python",
            runtime / "bin/python",
            "--sources",
            assets / "official-sources/atena",
            "--seed",
            0,
            "--workers",
            64,
            "--data-cache-size",
            32,
            "--update-interval",
            2048,
            "--batch-size",
            64,
            "--epochs",
            10,
            "--timesteps",
            204800,
            "--output",
            stage / "policies/atena",
        ],
        ["atena-runtime"],
    )
    
    for name in ("ppo", "random", "terminal", "grade"):
        initial = (
            checkpoint if name == "ppo" else stage / "policies" / name / "checkpoints/final.zip"
        )
        args = ["--checkpoint", initial] if name != "random" else []
        dependencies = [name] if name in {"terminal", "grade"} else []
        add(
            f"evaluate-{name}",
            1,
            [
                *kreda,
                "evaluate",
                "--config",
                config,
                *args,
                "--episodes",
                20,
                "--seed-base",
                300000,
                "--output",
                stage / "development" / name,
            ],
            dependencies,
        )
    for name in ("dora", "atena"):
        args = (
            ["--python", runtime / "bin/python", "--sources", assets / "official-sources/atena"]
            if name == "atena"
            else []
        )
        add(
            f"evaluate-{name}",
            1,
            [
                *baseline,
                f"evaluate-{name}",
                "--config",
                config,
                *args,
                "--checkpoint",
                stage / "policies" / name,
                "--episodes",
                20,
                "--seed-base",
                300000,
                "--output",
                stage / "development" / name,
            ],
            [name],
        )
    return tasks


def run_tasks(tasks, output, *, cpu_limit=28, poll_interval=2.0):
    
    output = Path(output)
    if len({t["name"] for t in tasks}) != len(tasks):
        raise ValueError("task names must be unique")
    names = {t["name"] for t in tasks}
    if any(t["cpus"] < 1 or t["cpus"] > cpu_limit or set(t["depends"]) - names for t in tasks):
        raise ValueError("invalid CPU reservation or dependency")
    (output / "logs").mkdir(exist_ok=False)
    states = {t["name"]: {"state": "pending", "cpus": t["cpus"]} for t in tasks}
    running = {}
    env = dict(os.environ)
    env.update(
        {
            key: "1"
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
    )
    env["PYTHONUNBUFFERED"] = "1"

    def save():
        temp = output / "status.json.tmp"
        write_json(temp, states)
        temp.replace(output / "status.json")

    try:
        while any(s["state"] in {"pending", "running"} for s in states.values()):
            for name, (process, stream) in list(running.items()):
                rc = process.poll()
                if rc is not None:
                    stream.close()
                    states[name].update(
                        state="completed" if rc == 0 else "failed",
                        returncode=rc,
                        finished=time.time(),
                    )
                    del running[name]
                    print(f"{name}: {states[name]['state']} (exit {rc})", flush=True)
            used = sum(states[name]["cpus"] for name in running)
            for task in tasks:
                name = task["name"]
                if states[name]["state"] != "pending":
                    continue
                dependencies = [states[d]["state"] for d in task["depends"]]
                if any(s in {"failed", "blocked"} for s in dependencies):
                    states[name].update(state="blocked", reason="dependency failed")
                elif (
                    all(s == "completed" for s in dependencies)
                    and used + task["cpus"] <= cpu_limit
                    and len(running) < 4
                ):
                    stream = (output / "logs" / f"{name}.log").open("x", encoding="utf-8")
                    try:
                        process = subprocess.Popen(
                            task["command"],
                            stdin=subprocess.DEVNULL,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            env=env,
                            start_new_session=os.name != "nt",
                        )
                    except OSError as exc:
                        stream.write(str(exc))
                        stream.close()
                        states[name].update(state="failed", error=str(exc))
                        continue
                    states[name].update(state="running", pid=process.pid, started=time.time())
                    running[name] = process, stream
                    used += task["cpus"]
                    print(
                        f"{name}: started pid={process.pid}, reserved CPUs={task['cpus']}",
                        flush=True,
                    )
            save()
            if not running and any(s["state"] == "pending" for s in states.values()):
                raise ValueError("unresolved task dependencies")
            if running:
                time.sleep(poll_interval)
    except BaseException:
        for process, stream in running.values():
            if process.poll() is None:
                if os.name == "nt":
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
            stream.close()
        raise
    return states


def preflight(project, assets, conda):
    from sb3_contrib import MaskablePPO

    from kreda.baselines.sources import verify_sources
    from kreda.baselines.targets import load_targets
    from kreda.rl.config import load_store
    from kreda.rl.io import verify_publication
    from kreda.rl.learning import FrozenEvidenceModel
    from kreda.rl.policy import assert_compatible, validate_checkpoint

    if not Path(conda).is_file():
        raise ValueError("conda executable missing")
    config, store, dataset_id, _ = load_store(project_path(project, 'configs/kreda/galaxy.yaml'))
    round_root = project / "artifacts/grade/round1-reuse"
    reward = FrozenEvidenceModel.load(round_root / "scorer-tuning-v1/runs/baseline32/seed0")
    if reward.kind != "reward" or reward.encoder.mode != "full" or reward.metadata["seed"] != 0:
        raise ValueError("expected frozen full-evidence seed0 reward")
    assert_compatible(reward, config, dataset_id)
    report = json.loads((round_root / "scorer-tuning-v1/report.json").read_text())
    if report["selected_model"] != "runs/baseline32/seed0":
        raise ValueError("selected reward differs from fixed stage plan")
    checkpoint = project / "artifacts/bootstrap/seed0/checkpoints/final.zip"
    meta = validate_checkpoint(checkpoint, store, dataset_id, config)
    if meta["seed"] != 0 or MaskablePPO.load(checkpoint, device="cpu").num_timesteps != 102400:
        raise ValueError("PPO initialization must be seed0 with 102400 interactions")
    verify_publication(round_root / "preference-dataset-final/pool")
    for method in ("atena", "dora"):
        verify_sources(method, assets / "official-sources" / method)
    targets, _ = load_targets(assets / "dora-targets-official-seed0", dataset_id, store)
    if len(targets) != 13486:
        raise ValueError("unexpected fixed DORA target set")
    return {
        "dataset_id": dataset_id,
        "reward_sha256": reward.artifact_hash,
        "initial_interactions": 102400,
        "adaptation_interactions": 102400,
        "external_interactions": 204800,
        "horizon": config.horizon,
        "development_episodes": 20,
        "development_seed_base": 300000,
        "quality_judging": "not run; common blind evaluator still required",
    }
