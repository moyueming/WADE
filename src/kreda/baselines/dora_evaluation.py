from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from kreda.baselines.dora_environment import DoraEnvironment
from kreda.baselines.dora_networks import DualActorCritic
from kreda.baselines.dora_reward import CounterCuriosity
from kreda.rl.data import trace_from_env
from kreda.rl.io import file_hash, publication, verify_publication, write_json, write_jsonl


def load_dora(directory, config, dataset_id, *, allow_smoke=True):
    directory = Path(directory)
    verify_publication(directory)
    metadata = json.loads((directory / "run_metadata.json").read_text(encoding="utf8"))
    if metadata.get("kind") != "dora-a3c-v1":
        raise ValueError("not a DORA A3C artifact")
    if metadata["smoke_only"] and not allow_smoke:
        raise ValueError("smoke DORA models cannot be used for formal evaluation")
    for key, expected in {"dataset_id": dataset_id, "context": config.context,
                          "horizon": config.horizon, "max_candidates": config.max_candidates}.items():
        if metadata[key] != expected:
            raise ValueError(f"DORA {key} mismatch")
    if metadata["checkpoint_sha256"] != file_hash(directory / "model.pt"):
        raise ValueError("DORA checkpoint hash mismatch")
    checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    columns = len(metadata["identity"].get("columns", [None] * 7))
    width = 1 + 3 * columns
    model = DualActorCritic(width * 10, width, 2 + 2 * columns, smoke=metadata["smoke_only"])
    model.load_state_dict(checkpoint["model"])
    model.cached_inference = metadata["options"].get("execution_backend") == "cached-v2"
    model.eval()
    return model, metadata, checkpoint["counters"], checkpoint["targets"]


def evaluate_dora(config, store, dataset_id, *, checkpoint, output, episodes=100,
                  seed_base=200000, allow_smoke=False, branch=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    model, metadata, frozen_counts, targets = load_dora(checkpoint, config, dataset_id,
                                                       allow_smoke=allow_smoke)
    env = DoraEnvironment(store, targets, horizon=config.horizon, context=config.context,
                          execution_backend=metadata["options"].get("execution_backend", "reference"))
    traces, diagnostics = [], []
    for seed in range(seed_base, seed_base + episodes):
        rng = np.random.default_rng(seed)
        state = env.reset(seed)
        steps = metadata["options"]["lstm_steps"]
        set_history = [np.full(env.width * 10, -1.) for _ in range(steps - 1)] + [state]
        op_history = [np.full(env.width, -1.) for _ in range(steps)]
        
        curiosity = CounterCuriosity(dict(frozen_counts), config.horizon)
        total_f, total_c = 0., 0.
        for step in range(config.horizon):
            if step==5 and branch is not None:
                rng=np.random.default_rng(seed+10000000*(branch+1))
            selected = model.sample("set_actor", set_history, env.set_mask(), rng)
            op_history = op_history[1:] + [env.operation_state(selected)]
            operation = model.sample("operation_actor", op_history, env.operation_mask(selected), rng)
            state, familiarity, _, key = env.step(selected, operation)
            total_f += familiarity
            total_c += curiosity.visit(key)
            set_history = set_history[1:] + [state]
        traces.append(trace_from_env(env.env, dataset_id=dataset_id, seed=seed,
                                     lineage_id=f"evaluation-{seed}", split="evaluation" if branch is None else "train",
                                     policy_source="DORA"))
        diagnostics.append({"seed": seed, "familiarity": total_f, "curiosity": total_c,
                            "target_coverage": len(env.reward.best) / len(env.reward.targets)})
    with publication(output) as out:
        write_jsonl(out / "traces.jsonl", traces)
        write_json(out / "metrics.json", {
            "method": "DORA", "sessions": episodes, "smoke_only": metadata["smoke_only"],
            "checkpoint_sha256": metadata["checkpoint_sha256"], "episodes": diagnostics,
            "scope": "native-reward diagnostics; not independent analytical quality",
        })
