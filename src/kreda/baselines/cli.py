from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from kreda.rl.release_protocol import ATENA_SLOTS, COMPUTE_THREADS, EVALUATION_EPISODES, POLICY_STEPS, TRAINING_SEEDS, evaluation_seed_base


def parser():
    root = argparse.ArgumentParser(description="Pinned ATENA and DORA baselines for KREDA")
    commands = root.add_subparsers(dest="command", required=True)
    sources = commands.add_parser("prepare-sources")
    sources.add_argument("--method", choices=["all", "atena", "dora"], default="all")
    sources.add_argument("--output", type=Path, default=Path("artifacts/official-sources"))
    runtime = commands.add_parser("prepare-atena-runtime")
    runtime.add_argument("--output", type=Path, default=Path("artifacts/runtime-atena"))
    targets = commands.add_parser("prepare-dora-targets")
    targets.add_argument("--config", type=Path, default=Path("configs/kreda/galaxy.yaml"))
    targets.add_argument("--sources", type=Path, default=Path("artifacts/official-sources/dora"))
    targets.add_argument("--seed", type=int, default=0)
    targets.add_argument("--per-class", type=int, default=100)
    targets.add_argument("--output", type=Path, required=True)
    for method in ["dora", "atena"]:
        for action in ["train", "evaluate"]:
            command = commands.add_parser(f"{action}-{method}")
            command.add_argument("--config", type=Path, default=Path("configs/kreda/galaxy.yaml"))
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--seed", type=int, choices=TRAINING_SEEDS, default=0)
            if method == "atena":
                command.add_argument("--python", type=Path, required=True,
                                     help="Isolated ATENA Python interpreter")
                command.add_argument("--sources", type=Path,
                                     default=Path("artifacts/official-sources/atena"))
            if action == "evaluate":
                command.add_argument("--checkpoint", type=Path, required=True)
                command.add_argument("--episodes", type=int, default=EVALUATION_EPISODES)
                command.add_argument("--seed-base", type=int)
                command.add_argument("--allow-smoke", action="store_true")
                continue
            command.add_argument("--timesteps", type=int, default=POLICY_STEPS)
            command.add_argument("--smoke", action="store_true",
                                 help="Marks artifact ineligible for formal evaluation")
            command.add_argument("--workers", type=int, default=1 if method == "dora" else ATENA_SLOTS)
            command.add_argument("--update-interval", type=int,
                                 default=20 if method == "dora" else 2048)
            if method == "dora":
                command.add_argument('--torch-threads', type=int, default=1,
                                     help='CPU threads per tensor operation within one A3C seed')
                command.add_argument('--parallel-networks', action='store_true',
                                     help='Update independent actors and critic concurrently within one seed')
                command.add_argument("--execution-backend", default="reference",
                                     choices=["reference", "cached-v2"])
                command.add_argument("--targets", type=Path, required=True)
                command.add_argument("--lstm-steps", type=int, default=5)
            else:
                command.add_argument('--encoded-statistics', action='store_true')
                command.add_argument('--dynamic-slots', action='store_true')
                command.add_argument('--env-processes', type=int, default=1,
                                     help='Persistent processes; 64 vector slots unchanged')
                command.add_argument("--execution-backend", default="official",
                                     choices=["official", "vectorized-v1", "cached-v2"],
                                     help="Opt-in equivalent vectorized Galaxy statistics")
                command.add_argument("--batch-size", type=int, default=64)
                command.add_argument("--epochs", type=int, default=10)
                command.add_argument("--stack-obs-num", type=int, default=3)
                command.add_argument("--data-cache-size", type=int, default=750,
                                     help="Official dataframe LRU capacity; execution cache only")
    return root


def prepare_runtime(output):
    if sys.version_info[:2] != (3, 11):
        raise ValueError("the tested ATENA compatibility runtime requires Python 3.11")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    subprocess.run([sys.executable, "-m", "venv", str(output)], check=True)
    interpreter = output / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run([str(interpreter), "-m", "pip", "install", "setuptools==68.2.2",
                    "wheel==0.41.3", "numpy==1.23.5"], check=True)
    subprocess.run([str(interpreter), "-m", "pip", "install", "--no-build-isolation", "-r",
                    str(Path(__file__).with_name("atena-runtime.txt"))], check=True)
    subprocess.run([str(interpreter), "-m", "pip", "check"], check=True)
    print(interpreter)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare-sources":
        from kreda.baselines.sources import prepare_sources
        for name in ["atena", "dora"] if args.method == "all" else [args.method]:
            print(prepare_sources(name, args.output / name))
        return
    if args.command == "prepare-atena-runtime":
        prepare_runtime(args.output)
        return
    from kreda.rl.config import load_store
    config, store, dataset_id, identity = load_store(args.config)
    if args.command.startswith("evaluate-") and args.seed_base is None:
        args.seed_base = evaluation_seed_base(args.seed)
    if args.command.startswith("train-") and not args.smoke:
        if args.timesteps != POLICY_STEPS:
            raise ValueError("standalone baselines must train for exactly 204800 interactions")
        if args.command == "train-dora" and (args.workers != 1 or args.torch_threads != COMPUTE_THREADS or args.parallel_networks):
            raise ValueError("DORA requires the single sampler release CPU profile")
        if args.command == "train-atena" and (args.workers != ATENA_SLOTS or args.env_processes != 1 or args.dynamic_slots):
            raise ValueError("ATENA requires in-process sequential environment slots")
    if args.command == "prepare-dora-targets":
        from kreda.baselines.targets import prepare_targets
        prepare_targets(args.sources, store, dataset_id, args.output,
                        seed=args.seed, per_class=args.per_class)
    elif args.command == "train-dora":
        from kreda.baselines.dora_a3c import A3CConfig, train_dora
        from kreda.baselines.targets import load_targets
        if args.timesteps <= 0 or args.timesteps % config.horizon:
            raise ValueError("DORA timesteps must be positive and divisible by horizon")
        targets, meta = load_targets(args.targets, dataset_id, store)
        options = A3CConfig(workers=args.workers, episodes=args.timesteps // config.horizon,
                            update_interval=args.update_interval, lstm_steps=args.lstm_steps,
                            smoke=args.smoke, execution_backend=args.execution_backend,
                            torch_threads=args.torch_threads, parallel_networks=args.parallel_networks)
        result = train_dora(config, store, dataset_id, identity, targets, meta,
                            output=args.output, seed=args.seed, options=options)
        print(json.dumps({k: result[k] for k in ["method", "actual_interactions", "smoke_only"]}))
    elif args.command == "evaluate-dora":
        from kreda.baselines.dora_evaluation import evaluate_dora
        evaluate_dora(config, store, dataset_id, checkpoint=args.checkpoint, output=args.output,
                       episodes=args.episodes, seed_base=args.seed_base, allow_smoke=args.allow_smoke)
    else:
        from kreda.baselines.atena import run_atena
        from kreda.rl.io import write_json
        request = {
            "dataset_path": str((args.config.resolve().parent / config.dataset_path).resolve()),
            "dataset_id": dataset_id, "dataset_sha256": identity["csv_sha256"],
            "context": config.context, "horizon": config.horizon, "row_limit": config.row_limit,
            "seed": args.seed,
            "histogram_edges": {c: [None, *e[1:-1], None] for c, e in store.bin_edges.items()},
        }
        del store
        if args.command == "train-atena":
            request.update({"workers": args.workers, "timesteps": args.timesteps,
                            "update_interval": args.update_interval, "batch_size": args.batch_size,
                            "epochs": args.epochs, "stack_obs_num": args.stack_obs_num,
                            "data_cache_size": args.data_cache_size,
                            "execution_backend": args.execution_backend,
                            "env_processes": args.env_processes,
                            'encoded_statistics': args.encoded_statistics,
                            'dynamic_slots': args.dynamic_slots,
                            "smoke_only": args.smoke})
        with tempfile.TemporaryDirectory(prefix="kreda-atena-") as directory:
            path = Path(directory) / "request.json"
            write_json(path, request)
            run_atena(args.python, args.sources, path, output=args.output,
                      mode="train" if args.command == "train-atena" else "evaluate",
                      checkpoint=getattr(args, "checkpoint", None),
                      episodes=getattr(args, "episodes", 200),
                      seed_base=getattr(args, "seed_base", 200000),
                      allow_smoke=getattr(args, "allow_smoke", False))
