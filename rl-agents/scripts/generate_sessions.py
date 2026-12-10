import argparse
from pathlib import Path

from sb3_contrib import MaskablePPO

from kreda.runtime import build_galaxy_environment
from kreda.sessions.repository import JsonlSessionRepository
from kreda.sessions.rollout import (
    RandomMaskedPolicy,
    StableBaselinesMaskedPolicy,
    generate_session,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate masked RL EDA sessions")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--row-limit", type=int)
    parser.add_argument("--run-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes must be positive")
    experiment_path = args.experiment.resolve()
    experiment, env, _ = build_galaxy_environment(
        experiment_path,
        row_limit=args.row_limit,
    )
    if experiment.algorithm == "random":
        if args.checkpoint is not None:
            raise SystemExit("the random experiment does not accept --checkpoint")
        policy = RandomMaskedPolicy(seed=args.seed)
    else:
        if args.checkpoint is None:
            raise SystemExit("initial PPO session generation requires --checkpoint")
        model = MaskablePPO.load(args.checkpoint, env=env)
        policy = StableBaselinesMaskedPolicy(model, str(args.checkpoint.resolve()))

    project_root = experiment_path.parents[2]
    run_id = args.run_id or f"sessions-seed{args.seed}"
    output = (
        project_root
        / "artifacts"
        / "experiments"
        / experiment.name
        / run_id
        / "sessions"
        / "sessions.jsonl"
    )
    repository = JsonlSessionRepository(output)
    for episode_offset in range(args.episodes):
        repository.append(generate_session(env, policy, seed=args.seed + episode_offset))
    print(output.resolve())


if __name__ == "__main__":
    main()
