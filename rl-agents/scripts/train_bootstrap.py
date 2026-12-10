

import argparse
import json
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import yaml

from kreda.agents.bootstrap import build_maskable_ppo
from kreda.agents.progress import RolloutProgressCallback
from kreda.config import load_experiment_config
from kreda.rl.release_protocol import COMPUTE_THREADS, HALFWAY, PPO_SLOTS, TRAINING_SEEDS, evaluation_seed_base
from kreda.runtime import build_galaxy_environment, build_vector_environment
from kreda.sessions.quality import evaluate_session_quality, validate_session_quality
from kreda.sessions.repository import JsonlSessionRepository
from kreda.sessions.rollout import StableBaselinesMaskedPolicy, generate_session
from kreda.training import resolve_total_timesteps, resolve_training_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a validity-only initial PPO agent")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=TRAINING_SEEDS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--row-limit", type=int)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--rollout-episodes", type=int, default=20)
    parser.add_argument("--evaluation-seed-base", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--vector-backend", choices=("dummy", "subproc"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--n-steps-per-worker", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--torch-num-threads", type=int)
    parser.add_argument("--total-timesteps", type=int)
    return parser.parse_args(argv)


def evaluation_seeds(seed_base, episode_count):
    if episode_count <= 0:
        raise ValueError("episode_count must be positive")
    return list(range(seed_base, seed_base + episode_count))


def validate_training_experiment(experiment):
    if experiment.algorithm != "maskable_ppo" or experiment.reward.mode != "validity":
        raise ValueError("bootstrap training requires validity-only PPO")


def build_reward_trace(*, session, transitions, reward_mode):
    if len(transitions) != len(session.steps):
        raise ValueError("reward trace length does not match session length")
    return {
        "session_id": session.session_id,
        "seed": session.seed,
        "reward_mode": reward_mode,
        "steps": [
            {"step_index": index,
             "validity_reward": float(transition["validity_reward"]),
             "total_reward": float(transition["total_reward"])}
            for index, transition in enumerate(transitions)
        ],
    }


def main(argv=None):
    args = parse_args(argv)
    experiment_path = args.experiment.resolve()
    experiment = load_experiment_config(experiment_path)
    validate_training_experiment(experiment)
    seeds = evaluation_seeds(args.evaluation_seed_base if args.evaluation_seed_base is not None
                             else evaluation_seed_base(args.seed), args.rollout_episodes)
    training = resolve_training_config(experiment.training, args)
    total = resolve_total_timesteps(experiment.total_timesteps, args.total_timesteps, training)
    if (total, training.num_workers, training.vector_backend, training.torch_num_threads, training.device) != (
        HALFWAY, PPO_SLOTS, "dummy", COMPUTE_THREADS, "cpu"
    ):
        raise ValueError("bootstrap must use the release CPU profile and stop at the halfway checkpoint")
    _, env, dataset_path = build_galaxy_environment(
        experiment_path, row_limit=args.row_limit, dataset_path_override=args.dataset_path,
    )
    root = experiment_path.parents[2]
    run_dir = root / "artifacts" / "experiments" / experiment.name / args.run_id
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {run_dir}")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    (run_dir / "INCOMPLETE").touch()
    resolved = experiment.model_dump(mode="json")
    resolved["training"] = training.model_dump(mode="json")
    resolved["total_timesteps"] = total
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    started = datetime.now(UTC)
    vector = build_vector_environment(
        store=env.store, max_steps=env.max_steps, max_candidates=env.max_candidates,
        allow_stop=env.allow_stop, num_workers=training.num_workers, base_seed=args.seed,
        vector_backend=training.vector_backend, experiment=experiment,
    )
    try:
        model = build_maskable_ppo(
            vector, seed=args.seed, n_steps=training.n_steps_per_worker,
            batch_size=training.batch_size, num_workers=training.num_workers,
            device=training.device, torch_num_threads=training.torch_num_threads,
        )
        model.learn(total_timesteps=total, callback=RolloutProgressCallback(
            total_timesteps=total, rollout_size=training.num_workers * training.n_steps_per_worker,
        ))
        model.save(checkpoint_dir / "final")
    finally:
        vector.close()
    checkpoint = checkpoint_dir / "final.zip"
    policy = StableBaselinesMaskedPolicy(model, str(checkpoint.resolve()))
    repository = JsonlSessionRepository(run_dir / "sessions" / "train_rollouts.jsonl")
    trace_path = run_dir / "rewards" / "evaluation_traces.jsonl"
    trace_path.parent.mkdir(parents=True)
    sessions = []
    with trace_path.open("w", encoding="utf-8") as stream:
        for seed in seeds:
            model.set_random_seed(seed)
            session = generate_session(env, policy, seed=seed, deterministic=False,
                                       identity_namespace=str(run_dir.resolve()))
            sessions.append(session)
            repository.append(session)
            stream.write(json.dumps(build_reward_trace(
                session=session, transitions=env.transitions, reward_mode="validity",
            )) + "\n")
    quality = evaluate_session_quality(sessions, expected_count=len(seeds), expected_steps=env.max_steps)
    (run_dir / "session_quality.json").write_text(quality.model_dump_json(indent=2), encoding="utf-8")
    validate_session_quality(quality)
    metadata = {
        "seed": args.seed, "reward": experiment.reward.model_dump(mode="json"),
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "dataset_path": str(dataset_path), "dataset_version": env.store.dataset_version,
        "environment_version": env.environment_version,
        "bin_edge_hash": _bin_edge_hash(env.store.serializable_bin_edges()),
        "fixed_horizon": {"max_steps": env.max_steps, "allow_stop": env.allow_stop},
        "parallel_training": {**training.model_dump(), "total_timesteps": total},
        "actual_interactions": model.num_timesteps,
        "session_generation": {"evaluation_seeds": seeds, "episode_count": len(seeds), "deterministic_actions": False},
        "started_at": started.isoformat(), "finished_at": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(root),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (run_dir / "INCOMPLETE").unlink()
    env.close()
    print(run_dir.resolve())


def _git_revision(project_root: Path) -> str | None:
    
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _bin_edge_hash(edges: dict[str, list[float]]) -> str:
    payload = json.dumps(edges, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
