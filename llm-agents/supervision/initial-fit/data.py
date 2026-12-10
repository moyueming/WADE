from __future__ import annotations

import math

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import digest
from kreda.rl.schema import Trace


def split_for(lineage):
    bucket = int(digest(lineage)[:8], 16) % 10
    return "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def trace_from_env(
    env, *, dataset_id, seed, lineage_id, split, prefix_length=0, policy_source="random"
):
    content = {
        "dataset_id": dataset_id,
        "context": env.context,
        "steps": [s.model_dump(mode="json") for s in env.steps],
    }
    return Trace(
        trace_id=digest(content),
        dataset_id=dataset_id,
        context=env.context,
        root=env.root,
        histogram_edges={
            c: [float(x) if math.isfinite(x) else None for x in edges]
            for c, edges in env.unwrapped.store.serializable_bin_edges().items()
        },
        steps=list(env.steps),
        seed=seed,
        horizon=env.unwrapped.max_steps,
        max_candidates=env.unwrapped.max_candidates,
        allow_stop=env.unwrapped.allow_stop,
        lineage_id=lineage_id,
        split=split,
        prefix_length=prefix_length,
        policy_source=policy_source,
    )


def enrich_legacy(store, session, *, context, dataset_id, max_candidates=10):
    env = EvidenceEnv(
        GalaxyEDAEnv(
            store,
            max_steps=len(session.steps),
            max_candidates=max_candidates,
            allow_stop=session.termination_reason == "stop",
        ),
        context=context,
    )
    env.reset(seed=session.seed)
    for expected in session.steps:
        action = env.unwrapped.action_catalog.encode(expected.action)
        _, _, _, _, info = env.step(action)
        if info["outcome"] != expected.outcome or info["row_counts"] != expected.result.row_counts:
            raise ValueError(
                f"legacy replay mismatch at step {expected.step_index}; check data and bin edges"
            )
    lineage = digest(
        {
            "dataset": dataset_id,
            "context": context,
            "anchor": [s.action.model_dump(mode="json") for s in env.steps[:5]],
        }
    )
    return trace_from_env(
        env,
        dataset_id=dataset_id,
        seed=session.seed,
        lineage_id=lineage,
        split=split_for(lineage),
        policy_source=session.policy_checkpoint or session.policy_type,
    )


def reconcile(pairs, responses, *, minimum_confidence=0.6):
    expected = {(p["pair_id"], order) for p in pairs for order in ("ab", "ba")}
    indexed = {}
    for response in responses:
        key = (response["pair_id"], response["orientation"])
        if key not in expected:
            raise ValueError(f"unexpected response {key}")
        if key in indexed:
            raise ValueError(f"duplicate response {key}")
        if response["winner"] not in {"A", "B", "Tie", "Abstain"}:
            raise ValueError("invalid judge winner")
        confidence = response["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (float, int))
            or not 0 <= confidence <= 1
        ):
            raise ValueError("invalid judge confidence")
        if not isinstance(response.get("reason"), str) or not response["reason"].strip():
            raise ValueError("judge reason required")
        indexed[key] = response
    if set(indexed) != expected:
        raise ValueError(f"missing judge responses: {len(expected - set(indexed))}")
    accepted, rejected = [], []
    for pair in pairs:
        a, b = (indexed[(pair["pair_id"], o)] for o in ("ab", "ba"))
        mapped = {"A": "B", "B": "A", "Tie": "Tie", "Abstain": "Abstain"}[b["winner"]]
        reason = None
        if a["winner"] in {"Tie", "Abstain"} or b["winner"] in {"Tie", "Abstain"}:
            reason = "abstain_or_tie"
        elif a["winner"] != mapped:
            reason = "inconsistent"
        elif min(a["confidence"], b["confidence"]) < minimum_confidence:
            reason = "low_confidence"
        if reason:
            rejected.append({"pair_id": pair["pair_id"], "reason": reason})
        else:
            accepted.append({"pair_id": pair["pair_id"], "target": float(a["winner"] == "A")})
    return accepted, rejected
