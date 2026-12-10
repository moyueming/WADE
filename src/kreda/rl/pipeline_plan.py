
import json
from pathlib import Path

from kreda._compat import project_path

METHODS = ("ppo", "grade", "terminal", "atena", "dora", "random")
LABELS = {"ppo": "PPO", "grade": "KREDA", "terminal": "KREDA (no Phi)",
          "atena": "ATENA", "dora": "DORA", "random": "Random"}


def model_id(method, seed):
    return f"source-ppo-{seed}" if method == "ppo" else f"train-{method}-{seed}"


def build_plan(code, project, output, *, fresh_atena=False, previous_output=None):
    code, project, output = map(Path, (code, project, output))
    root = project / "artifacts/grade/round1-reuse"
    initial = root / "mainline-seed0-v1"
    extra = root / "mainline-extra-seeds-v1"
    tasks = []

    def add(kind, method, seed, candidates, depends=(), **values):
        tasks.append({"id": f"{kind}-{method}-{seed}", "kind": kind, "method": method,
                      "seed": seed, "depends": list(depends),
                      "candidates": [str(p) for p in candidates],
                      "code": str(code), "project": str(project), "output_root": str(output),
                      **values})

    for seed in range(5):
        add("source", "ppo", seed, [project / f"artifacts/bootstrap/seed{seed}"])
    for seed in range(5):
        for method in ("grade", "terminal", "atena", "dora"):
            if method in {"grade", "terminal"}:
                candidates = [(initial if seed == 0 else extra / f"seed{seed}") / "policies" / method]
                depends = [model_id("ppo", seed)]
            else:
                candidates = [initial / "policies" / method] if seed == 0 else []
                if method == "atena" and seed == 0:
                    candidates.insert(0, initial / "atena-performance-r7/policy")
                depends = [f"development-{method}-0"] if seed else []
            add("train", method, seed, candidates, depends,
                interactions=102400 if method in {"grade", "terminal"} else 204800)
        for method in METHODS:
            candidates = []
            if seed == 0:
                candidates = [initial / "development" / method]
                if method == "atena":
                    candidates.insert(0, initial / "atena-performance-r7/development")
            elif method in {"grade", "terminal", "ppo"}:
                candidates = [extra / f"seed{seed}/development" / method]
            deps = [] if method == "random" else [model_id(method, seed)]
            add("development", method, seed, candidates, deps, episodes=20,
                seed_base=300000 + (seed * 1000 if method == "random" else 0))
    previous = {}
    if previous_output is not None:
        status = Path(previous_output) / "status.json"
        if status.exists():
            previous = json.loads(status.read_text())
    for task in tasks:
        if fresh_atena and task["method"] == "atena":
            task.update(candidates=[], fresh_atena=True)
            continue
        old = previous.get(task["id"], {})
        paths = [a["path"] for a in reversed(old.get("attempts", []))]
        if old.get("receipt"):
            paths.insert(0, old["receipt"]["path"])
        for path in paths:
            resolved = Path(path).resolve()
            if not (resolved.is_relative_to(project.resolve())
                    or resolved.is_relative_to(Path(previous_output).resolve())):
                raise ValueError(f"previous artifact outside project/queue: {path}")
        task["candidates"] = list(dict.fromkeys([*paths, *task["candidates"]]))
    return tasks


def command(task, resolved, destination, *, python):
    method, seed, kind = task["method"], task["seed"], task["kind"]
    code, project = Path(task["code"]), Path(task["project"])
    root = project / "artifacts/grade/round1-reuse"
    initial = root / "mainline-seed0-v1"
    kreda = [python, "-u", str(project_path(code, 'scripts/kreda_rl.py'))]
    baseline = [python, "-u", str(project_path(code, 'scripts/kreda_baselines.py'))]
    common = ["--config", project_path(project, 'configs/kreda/galaxy.yaml'), "--output", destination]
    runtime = ["--python", initial / "atena-recovery-v1/runtime-atena/bin/python",
               "--sources", code / "baseline-assets/official-sources/atena"]
    if kind == "train":
        if method in {"grade", "terminal"}:
            parent = Path(resolved[model_id("ppo", seed)]["path"])
            args = [*kreda, "train-policy", *common,
                    "--reward", root / "scorer-tuning-v1/runs/baseline32/seed0",
                    "--mode", "potential" if method == "grade" else "terminal",
                    *(["--potential", initial / "potential"] if method == "grade" else []),
                    "--initial-checkpoint", parent / "checkpoints/final.zip",
                    "--workers", 16, "--backend", "dummy", "--rollout-steps", 256,
                    "--batch-size", 512, "--threads", 1]
        elif method == "atena":
            args = [*baseline, "train-atena", *common, *runtime, "--workers", 64,
                    "--data-cache-size", 32, "--execution-backend", task.get("execution_backend", "vectorized-v1"),
                    "--update-interval", 2048, "--batch-size", 64, "--epochs", 10]
            if task.get("execution_backend") == "cached-v2":
                args.extend(["--env-processes", task.get('atena_env_processes', 1)])
            if task.get('encoded_statistics'):
                args.append('--encoded-statistics')
            if task.get('dynamic_slots'):
                args.append('--dynamic-slots')
        else:
            args = [*baseline, "train-dora", *common, "--workers", task.get('dora_workers', 1),
                    "--targets", code / "baseline-assets/dora-targets-official-seed0"]
            if task.get("execution_backend"):
                args.extend(["--execution-backend", task["execution_backend"]])
            if 'dora_torch_threads' in task:
                args.extend(['--torch-threads', task['dora_torch_threads']])
            if task.get('dora_parallel_networks'):
                args.append('--parallel-networks')
        return list(map(str, [*args, "--seed", seed, "--timesteps", task["interactions"]]))
    if kind != "development":
        raise ValueError("source checkpoints are required inputs, not new training jobs")
    parent = Path(resolved[model_id(method, seed)]["path"]) if method != "random" else None
    if method in {"atena", "dora"}:
        args = [*baseline, f"evaluate-{method}", *common, "--checkpoint", parent,
                *(runtime if method == "atena" else [])]
    else:
        args = [*kreda, "evaluate", *common,
                *(["--checkpoint", parent / "checkpoints/final.zip"] if parent else [])]
    return list(map(str, [*args, "--episodes", task["episodes"], "--seed-base", task["seed_base"]]))
