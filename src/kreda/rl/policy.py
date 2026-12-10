from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from kreda.agents.bootstrap import build_maskable_ppo
from kreda.baselines.names import method_name
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.collection import choose_action
from kreda.rl.data import trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import file_hash, publication, write_json, write_jsonl
from kreda.rl.learning import FrozenEvidenceModel
from kreda.rl.release_protocol import COMPUTE_THREADS, HALFWAY, PPO_SLOTS, TRAINING_SEEDS, training_window

ADAPTED_POLICY_KINDS = {"grade-policy-v1", "grade-control-policy-v1"}


def assert_compatible(model, config, dataset_id):
    for name, value in (
        ("dataset_id", dataset_id),
        ("context", config.context),
        ("horizon", config.horizon),
        ("max_candidates", config.max_candidates),
    ):
        if model.metadata[name] != value:
            raise ValueError(f"model/environment mismatch: {name}")


def validate_source_data(metadata, store, dataset_id):
    
    expected = metadata.get("bin_edge_hash")
    if expected is not None:
        payload = json.dumps(store.serializable_bin_edges(), sort_keys=True, separators=(",", ":"))
        actual = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if expected != actual:
            raise ValueError("initial checkpoint bin edges mismatch")
    if (metadata.get("kind") in ADAPTED_POLICY_KINDS or metadata.get("release_initialization")) and metadata.get("dataset_id") != dataset_id:
        raise ValueError("checkpoint dataset mismatch")


def validate_checkpoint(checkpoint, store, dataset_id, config):
    metadata_path = Path(checkpoint).resolve().parent.parent / "run_metadata.json"
    if not metadata_path.is_file():
        raise ValueError("checkpoint run_metadata.json required for compatibility validation")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_source_data(metadata, store, dataset_id)
    if metadata.get("checkpoint_sha256") and metadata["checkpoint_sha256"] != file_hash(checkpoint):
        raise ValueError("checkpoint hash mismatch")
    horizon = metadata.get("fixed_horizon", {})
    if horizon and (
        horizon.get("max_steps") != config.horizon or horizon.get("allow_stop") is not False
    ):
        raise ValueError("legacy checkpoint fixed horizon mismatch")
    if metadata.get("kind") in ADAPTED_POLICY_KINDS:
        for key in ("context", "horizon", "max_candidates"):
            if metadata[key] != getattr(config, key):
                raise ValueError(f"checkpoint configuration mismatch: {key}")
    return metadata


def _initialization(checkpoint, seed):
    checkpoint = Path(checkpoint).resolve()
    metadata = json.loads(
        (checkpoint.parent.parent / "run_metadata.json").read_text(encoding="utf-8")
    )
    if metadata.get("seed") != seed:
        raise ValueError("initialization seed mismatch")
    mode = metadata.get("reward", {}).get("mode")
    if mode not in {"validity", "task"} and metadata.get("kind") != "grade-policy-v1":
        raise ValueError("initialization must be Validity PPO or a previous KREDA policy")
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint),
        "source_metadata": metadata,
        "transfer_mode": "policy_state_fresh_optimizer",
    }


def train_policy(
    config,
    store,
    dataset_id,
    identity,
    *,
    reward_path,
    potential_path,
    mode,
    checkpoint,
    output,
    seed,
    workers=PPO_SLOTS,
    backend="dummy",
    rollout_steps=256,
    batch_size=512,
    timesteps=HALFWAY,
    threads=COMPUTE_THREADS,
    release_round=None,
    feedback_binding=None,
):
    if workers < 1 or rollout_steps < 1 or timesteps < 1 or timesteps % (workers * rollout_steps):
        raise ValueError("timesteps must be positive and divisible by workers * rollout_steps")
    execution=getattr(store,"_wade_execution",None)
    if execution is not None and backend=="subproc":
        raise ValueError("use --backend shared for a common physical executor")
    if backend not in ("subproc","shared","dummy"):
        raise ValueError("unknown vector backend")
    if backend == "subproc" and (sys.platform != "linux" or workers < 2):
        raise ValueError("subproc requires Linux and at least two workers; use dummy locally")
    if mode not in {"terminal", "potential"}:
        raise ValueError("invalid reward mode")
    if reward_path is None:
        raise ValueError("KREDA adaptation requires a reward artifact")
    reward = FrozenEvidenceModel.load(reward_path)
    if reward.kind != "reward":
        raise ValueError("expected reward artifact")
    assert_compatible(reward, config, dataset_id)
    potential = None
    if mode == "potential":
        if potential_path is None:
            raise ValueError("potential mode requires a fitted potential")
        potential = FrozenEvidenceModel.load(potential_path, reward_path=reward_path)
        assert_compatible(potential, config, dataset_id)
        if potential.kind != "potential":
            raise ValueError("expected potential artifact")
    elif potential_path is not None:
        raise ValueError("potential artifact only applies to potential mode")
    if seed not in TRAINING_SEEDS:
        raise ValueError("policy seed is outside the release protocol")
    initialization = _initialization(checkpoint, seed)
    source_meta = validate_checkpoint(checkpoint, store, dataset_id, config)
    start = HALFWAY
    if release_round is not None:
        start, end = training_window(release_round)
        if mode != 'potential' or not feedback_binding or timesteps != end - start:
            raise ValueError('invalid PPO release round configuration')
    if release_round == 'refresh':
        if (source_meta.get('release_round'), source_meta.get('total_policy_interactions')) != ('initial', start):
            raise ValueError('PPO refresh requires the same seed initial WADE checkpoint')
        initialization['transfer_mode'] = 'policy_and_optimizer_state'
    elif source_meta.get('reward', {}).get('mode') not in {'validity', 'task'}:
        raise ValueError('initial WADE training requires an initialization checkpoint')
    elif release_round == 'initial' and not source_meta.get('release_initialization'):
        raise ValueError('initial WADE training requires an untrained PPO checkpoint')
    if source_meta.get("kind") in ADAPTED_POLICY_KINDS and (
        source_meta["dataset_id"] != dataset_id or source_meta["context"] != config.context
    ):
        raise ValueError("previous KREDA policy context/data mismatch")
    
    torch.set_num_threads(threads)

    def factory():
        torch.set_num_threads(1)
        base = GalaxyEDAEnv(
            store, max_steps=config.horizon, max_candidates=config.max_candidates, allow_stop=False,
        )
        return EvidenceEnv(
            base, context=config.context, reward_model=reward, potential=potential,
            mode=mode,
        )

    from kreda.rl.shared_vec import SharedVecEnv
    vector = (
        SubprocVecEnv([factory for _ in range(workers)], start_method="fork")
        if backend == "subproc"
        else (SharedVecEnv if backend=="shared" else DummyVecEnv)([factory for _ in range(workers)])
    )
    try:
        model = build_maskable_ppo(
            vector,
            seed=seed + (start if release_round == 'refresh' else 0),
            n_steps=rollout_steps,
            batch_size=batch_size,
            num_workers=workers,
            torch_num_threads=threads,
        )
        source = MaskablePPO.load(checkpoint, device="cpu")
        if source.num_timesteps != start:
            raise ValueError('PPO source interaction count does not match the stage start')
        if (
            model.observation_space != source.observation_space
            or model.action_space != source.action_space
        ):
            raise ValueError("initial checkpoint observation/action space mismatch")
        model.policy.load_state_dict(source.policy.state_dict(), strict=True)
        if release_round == 'refresh':
            model.policy.optimizer.load_state_dict(source.policy.optimizer.state_dict())
        with publication(output) as path:
            checkpoints = path / "checkpoints"
            checkpoints.mkdir()
            metadata = {
                "kind": "grade-policy-v1",
                "seed": seed,
                "dataset_id": dataset_id,
                "dataset_identity": identity,
                "context": config.context,
                "horizon": config.horizon,
                "max_candidates": config.max_candidates,
                "reward": {"mode": mode, "artifact_hash": reward.artifact_hash},
                "potential_hash": potential.artifact_hash if potential else None,
                "initialization": initialization,
                "gamma": 1.0,
                "horizon_termination": "terminal_without_value_bootstrap",
                "new_interactions": timesteps,
                "workers": workers,
                "rollout_steps": rollout_steps,
                "batch_size": batch_size,
                "policy_observation": "legacy-current-state; no explicit history/context input",
            }
            if release_round is not None:
                metadata.update(release_round=release_round, stage_start_interactions=start,
                                feedback_binding=feedback_binding,
                                wade_interactions=end)
            metadata["method_label"] = method_name(metadata)
            write_json(path / "run_metadata.json", metadata)
            class RolloutCheckpoint(CheckpointCallback):
                def _on_rollout_start(self):
                    if execution is not None:
                        execution.reset_policy(f"{seed}:{self.num_timesteps}")

            callback = RolloutCheckpoint(
                save_freq=max(1, timesteps // (workers * 4)),
                save_path=str(checkpoints),
                name_prefix="stage",
            )
            model.verbose = 1
            if release_round:
                model.num_timesteps = start
            model.learn(total_timesteps=timesteps, callback=callback, reset_num_timesteps=not release_round)
            model.save(checkpoints / "final")
            metadata["checkpoint_sha256"] = file_hash(checkpoints / "final.zip")
            stage_steps = int(model.num_timesteps - start if release_round else model.num_timesteps)
            if stage_steps != timesteps:
                raise ValueError('unexpected PPO interaction count')
            metadata["actual_interactions"] = stage_steps
            metadata["total_policy_interactions"] = start + stage_steps
            if execution is not None:
                metadata["physical_execution"]=execution.report()
            write_json(path / "run_metadata.json", metadata)
    finally:
        vector.close()


def evaluate_policy(
    config, store, dataset_id, *, checkpoint, reward_path, output, episodes=100, seed_base=10000
):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    reward = FrozenEvidenceModel.load(reward_path) if reward_path else None
    if reward:
        assert_compatible(reward, config, dataset_id)
    source_metadata = validate_checkpoint(checkpoint, store, dataset_id, config) if checkpoint else None
    label = method_name(source_metadata)
    policy = MaskablePPO.load(checkpoint, device="cpu") if checkpoint else None
    env = EvidenceEnv(
        GalaxyEDAEnv(
            store, max_steps=config.horizon, max_candidates=config.max_candidates, allow_stop=False
        ),
        context=config.context,
    )
    traces, scores, rates = [], [], []
    for seed in range(seed_base, seed_base + episodes):
        env.reset(seed=seed)
        if policy:
            policy.set_random_seed(seed)
        rng = np.random.default_rng(seed)
        for _ in range(config.horizon):
            env.step(choose_action(env, rng, policy))
        trace = trace_from_env(
            env,
            dataset_id=dataset_id,
            seed=seed,
            lineage_id=f"evaluation-{seed}",
            split="evaluation",
            policy_source=str(checkpoint or "random"),
        )
        traces.append(trace)
        rates.append(sum(s.outcome == "valid" for s in trace.steps) / len(trace.steps))
        if reward:
            scores.append(reward.score(trace.steps, trace.root, trace.context))
    with publication(output) as path:
        write_jsonl(path / "traces.jsonl", traces)
        write_json(
            path / "metrics.json",
            {
                "sessions": episodes,
                "physical_execution":store._wade_execution.report() if getattr(store,"_wade_execution",None) else None,
                "method_label": label,
                "seed_base": seed_base,
                "effective_action_rate": float(np.mean(rates)),
                "mean_reward_model_score": float(np.mean(scores)) if scores else None,
                "reward_hash": reward.artifact_hash if reward else None,
                "checkpoint_sha256": file_hash(checkpoint) if checkpoint else None,
                "scope": "diagnostic only; not independent analytical quality evaluation",
            },
        )
