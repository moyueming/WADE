

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from kreda._compat import project_path
from kreda.rl.io import file_hash, write_json


def build_extra_plan(code, project, initial, output, python, seeds):
    code, project, initial, output = map(Path, (code, project, initial, output))
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - {1, 2, 3, 4}:
        raise ValueError("choose distinct planned policy seeds from 1, 2, 3, 4")
    reward = project / "artifacts/grade/round1-reuse/scorer-tuning-v1/runs/baseline32/seed0"
    cli = [str(python), str(project_path(code, 'scripts/kreda_rl.py'))]
    config = project_path(project, 'configs/kreda/galaxy.yaml')
    tasks = []

    def add(name, seed, kind, command, depends=()):
        tasks.append(
            {
                "name": name,
                "seed": seed,
                "kind": kind,
                "command": [str(v) for v in command],
                "depends": list(depends),
            }
        )

    for seed in seeds:
        checkpoint = project / f"artifacts/bootstrap/seed{seed}/checkpoints/final.zip"
        stage = output / f"seed{seed}"
        for method, mode in (("grade", "potential"), ("terminal", "terminal")):
            name = f"seed{seed}-{method}"
            policy = stage / "policies" / method
            add(
                name,
                seed,
                "train",
                [
                    *cli,
                    "train-policy",
                    "--config",
                    config,
                    "--reward",
                    reward,
                    "--mode",
                    mode,
                    *(["--potential", initial / "potential"] if method == "grade" else []),
                    "--initial-checkpoint",
                    checkpoint,
                    "--seed",
                    seed,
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
                    policy,
                ],
            )
            add(
                f"evaluate-{name}",
                seed,
                "evaluate",
                [
                    *cli,
                    "evaluate",
                    "--config",
                    config,
                    "--checkpoint",
                    policy / "checkpoints/final.zip",
                    "--episodes",
                    20,
                    "--seed-base",
                    300000,
                    "--output",
                    stage / "development" / method,
                ],
                [name],
            )
        add(
            f"evaluate-seed{seed}-ppo",
            seed,
            "evaluate",
            [
                *cli,
                "evaluate",
                "--config",
                config,
                "--checkpoint",
                checkpoint,
                "--episodes",
                20,
                "--seed-base",
                300000,
                "--output",
                stage / "development/ppo",
            ],
        )
    return tasks


def admission_reason(sample, kind):
    cores, memory = (12, 20) if kind == "train" else (1, 4)
    if sample["cores"] + cores > 28:
        return f"CPU: sampled {sample['cores']:.1f} + requested {cores} > 28"
    if sample["available_gib"] < memory:
        return f"memory: available {sample['available_gib']:.1f} GiB < {memory} GiB"
    return None


def sample_resources(cgroup=Path("/sys/fs/cgroup"), interval=5):
    def usage():
        values = dict(line.split() for line in (cgroup / "cpu.stat").read_text().splitlines())
        return int(values["usage_usec"])

    before, start = usage(), time.monotonic()
    time.sleep(interval)
    cores = (usage() - before) / 1e6 / (time.monotonic() - start)
    limit = int((cgroup / "memory.max").read_text())
    current = int((cgroup / "memory.current").read_text())
    return {
        "cores": cores,
        "available_gib": (limit - current) / 1024**3,
        "memory_used_gib": current / 1024**3,
    }


def preflight_extra(project, initial, seeds):
    import torch
    from sb3_contrib import MaskablePPO

    from kreda.rl.config import load_store
    from kreda.rl.io import verify_publication
    from kreda.rl.learning import FrozenEvidenceModel
    from kreda.rl.policy import assert_compatible, validate_checkpoint

    torch.set_num_threads(1)
    project, initial = Path(project), Path(initial)
    config_path = project_path(project, 'configs/kreda/galaxy.yaml')
    config, store, dataset_id, identity = load_store(config_path)
    reward_path = project / "artifacts/grade/round1-reuse/scorer-tuning-v1/runs/baseline32/seed0"
    reward = FrozenEvidenceModel.load(reward_path)
    potential = FrozenEvidenceModel.load(initial / "potential", reward_path=reward_path)
    for model, kind in ((reward, "reward"), (potential, "potential")):
        assert_compatible(model, config, dataset_id)
        if model.kind != kind:
            raise ValueError(f"expected frozen {kind}")
    if reward.encoder.mode != "full" or reward.metadata["seed"] != 0:
        raise ValueError("expected deployed full-evidence seed0 R")
    verify_publication(initial / "potential")
    checkpoints = {}
    for seed in seeds:
        path = project / f"artifacts/bootstrap/seed{seed}/checkpoints/final.zip"
        metadata = validate_checkpoint(path, store, dataset_id, config)
        if (
            metadata.get("seed") != seed
            or MaskablePPO.load(path, device="cpu").num_timesteps != 102400
        ):
            raise ValueError(f"seed{seed} PPO must have matching seed and 102400 interactions")
        checkpoints[str(seed)] = {"path": str(path), "sha256": file_hash(path)}
    return {
        "dataset_id": dataset_id,
        "identity": identity,
        "config_sha256": file_hash(config_path),
        "reward_sha256": reward.artifact_hash,
        "potential_sha256": potential.artifact_hash,
        "initializations": checkpoints,
        "adaptation_interactions": 102400,
        "total_policy_interactions": 204800,
        "quality_judging": "not run",
        "scope": "remaining KREDA variants and PPO development rollouts only",
    }


def run_extra_tasks(
    tasks, output, *, lanes, resource_probe=sample_resources, poll_interval=2, warmup_seconds=60
):
    
    output = Path(output)
    names = {t["name"] for t in tasks}
    if len(names) != len(tasks) or not 1 <= len(lanes) <= 2:
        raise ValueError("unique task names and one or two lanes required")
    remaining = {t["name"]: set(t["depends"]) for t in tasks}
    ordered = set()
    while remaining:
        ready = {name for name, deps in remaining.items() if deps <= ordered}
        if not ready:
            raise ValueError("missing or cyclic dependency")
        ordered.update(ready)
        remaining = {name: deps for name, deps in remaining.items() if name not in ready}
    (output / "logs").mkdir(exist_ok=False)
    states = {t["name"]: {"state": "pending"} for t in tasks}
    running = {}
    next_admission, last_notice = 0.0, float("-inf")
    environment = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        environment[key] = "1"
    environment["PYTHONUNBUFFERED"] = "1"

    def save():
        temporary = output / "status.json.tmp"
        write_json(temporary, states)
        temporary.replace(output / "status.json")

    save()
    try:
        while any(s["state"] in {"pending", "running"} for s in states.values()):
            for name, (process, stream, lane) in list(running.items()):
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
            eligible = []
            for task in tasks:
                if states[task["name"]]["state"] != "pending":
                    continue
                deps = [states[d]["state"] for d in task["depends"]]
                if any(s in {"failed", "blocked", "interrupted"} for s in deps):
                    states[task["name"]].update(state="blocked", reason="dependency failed")
                elif all(s == "completed" for s in deps):
                    eligible.append(task)
            occupied = {lane for _, _, lane in running.values()}
            free = [lane for lane in range(len(lanes)) if lane not in occupied]
            if eligible and free and time.monotonic() >= next_admission:
                sample = resource_probe()
                with (output / "resources.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"time": time.time(), **sample}) + "\n")
                admitted = None
                for task in eligible:
                    reason = admission_reason(sample, task["kind"])
                    states[task["name"]]["waiting_reason"] = reason
                    if reason is None:
                        admitted = task
                        break
                if admitted:
                    name, lane = admitted["name"], free[0]
                    command = [*lanes[lane], *admitted["command"]]
                    stream = (output / "logs" / f"{name}.log").open("x", encoding="utf-8")
                    try:
                        process = subprocess.Popen(
                            command,
                            stdin=subprocess.DEVNULL,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            env=environment,
                            start_new_session=os.name != "nt",
                        )
                    except OSError as exc:
                        stream.write(str(exc))
                        stream.close()
                        states[name].update(state="failed", error=str(exc))
                    else:
                        states[name].update(
                            state="running",
                            pid=process.pid,
                            lane=lane,
                            started=time.time(),
                            command=command,
                            admission=sample,
                        )
                        running[name] = process, stream, lane
                        print(
                            f"{name}: started pid={process.pid}, lane={lane}; "
                            f"before launch {sample['cores']:.1f} cores used, "
                            f"{sample['available_gib']:.1f} GiB available",
                            flush=True,
                        )
                        next_admission = time.monotonic() + warmup_seconds
                elif time.monotonic() - last_notice >= 60:
                    print(f"Waiting for spare resources: {sample}", flush=True)
                    last_notice = time.monotonic()
            save()
            if any(s["state"] in {"pending", "running"} for s in states.values()):
                time.sleep(poll_interval)
    except BaseException:
        for name, (process, stream, _) in running.items():
            if process.poll() is None:
                if os.name == "nt":
                    process.terminate()
                else:
                    os.killpg(process.pid, signal.SIGTERM)
            stream.close()
            states[name].update(state="interrupted", finished=time.time())
        save()
        raise
    return states
