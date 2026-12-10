

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.collection import choose_action, collect_pairs, validate_corpus
from kreda.rl.data import trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import (
    digest,
    file_hash,
    publication,
    read_jsonl,
    verify_publication,
    write_json,
    write_jsonl,
)
from kreda.rl.reuse import make_pair
from kreda.rl.schema import Trace


def _same_evidence(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_evidence(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_evidence(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
    return left == right


def branch_from_trace(env, base, depth, policy, seed, policy_source):
    if policy is not None:
        policy.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    env.reset(seed=base.seed)
    for expected in base.steps[:depth]:
        env.step(env.unwrapped.action_catalog.encode(expected.action))
    if not _same_evidence(
        [s.model_dump(mode="json") for s in env.steps],
        [s.model_dump(mode="json") for s in base.steps[:depth]],
    ) or not _same_evidence(env.root.model_dump(mode="json"), base.root.model_dump(mode="json")):
        raise ValueError("audited prefix no longer matches current environment")
    
    env.steps = list(base.steps[:depth])
    env.root = base.root
    first = env.unwrapped.action_catalog.encode(base.steps[depth].action)
    for i in range(depth, base.horizon):
        env.step(choose_action(env, rng, policy, exclude=first if i == depth else None))
    trace = trace_from_env(
        env,
        dataset_id=base.dataset_id,
        seed=seed,
        lineage_id=base.lineage_id,
        split=base.split,
        prefix_length=depth,
        policy_source=policy_source,
    )
    return trace, make_pair(base, trace, depth)


def _save_group(path, traces, pairs, **metadata):
    validate_corpus(traces, pairs)
    value = {"traces": [t.model_dump(mode="json") for t in traces], "pairs": pairs, **metadata}
    temp = path.with_suffix(".tmp")
    write_json(temp, {"sha256": digest(value), "content": value})
    temp.replace(path)


def _load_group(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    value = record["content"]
    if digest(value) != record["sha256"]:
        raise ValueError(f"corrupt progress group: {path}")
    traces = [Trace.model_validate(t) for t in value["traces"]]
    validate_corpus(traces, value["pairs"])
    return traces, value["pairs"]


def complete_reuse(
    config,
    store,
    dataset_id,
    identity,
    reused,
    output,
    *,
    policies,
    policy_sources,
    seed_base=120000,
    max_attempts=5000,
):
    reused, output = Path(reused), Path(output)
    verify_publication(reused)
    manifest = json.loads((reused / "manifest.json").read_text(encoding="utf-8"))
    if manifest["kind"] != "grade-reuse-v1" or manifest["dataset_id"] != dataset_id:
        raise ValueError("reuse artifact does not match dataset")
    if not policies or len(policies) != len(policy_sources):
        raise ValueError("policies and provenance required")
    originals = [Trace.model_validate(r) for r in read_jsonl(reused / "traces.jsonl")]
    original_pairs = read_jsonl(reused / "pairs.jsonl")
    validate_corpus(originals, original_pairs)
    for t in originals:
        if (
            t.context != config.context
            or t.horizon != config.horizon
            or t.max_candidates != config.max_candidates
            or t.allow_stop
        ):
            raise ValueError("reuse artifact does not match task configuration")
    protocol = {
        "reuse_sha256": file_hash(reused / "files.json"),
        "dataset_id": dataset_id,
        "config": config.model_dump(mode="json"),
        "policy_sources": policy_sources,
        "seed_base": seed_base,
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("completion protocol changed; use a new output directory")
    else:
        write_json(protocol_path, protocol)
    final = output / "pool"
    if final.exists():
        verify_publication(final)
        print(f"Completion already finished: {final}", flush=True)
        return
    group_dir = output / "groups"
    group_dir.mkdir(exist_ok=True)
    traces = {t.trace_id: t for t in originals}
    pairs = list(original_pairs)
    env = EvidenceEnv(
        GalaxyEDAEnv(
            store, max_steps=config.horizon, max_candidates=config.max_candidates, allow_stop=False
        ),
        context=config.context,
    )
    pending = read_jsonl(reused / "pending.jsonl")
    for i, task in enumerate(pending):
        filename = group_dir / f"reused-{task['lineage_id']}-{task['prefix_length']}.json"
        if filename.exists():
            added_traces, added_pairs = _load_group(filename)
        else:
            policy_i = i % len(policies)
            base = traces[task["base_trace_id"]]
            trace, pair = branch_from_trace(
                env,
                base,
                task["prefix_length"],
                policies[policy_i],
                seed_base + i,
                policy_sources[policy_i],
            )
            added_traces, added_pairs = [base, trace], [pair]
            _save_group(filename, added_traces, added_pairs, source="legacy-prefix-completion")
        for t in added_traces:
            traces.setdefault(t.trace_id, t)
        pairs.extend(added_pairs)
        print(f"complete old branch {i + 1}/{len(pending)} pairs={len(pairs)}", flush=True)
    env.close()
    lineages = {t.lineage_id for t in originals}
    target_groups = manifest["target_anchor_groups"]
    depths = manifest["prefix_lengths"]
    attempt = 0
    while len(lineages) < target_groups:
        if attempt >= max_attempts:
            raise ValueError("new prefix attempt limit reached; resume with larger --max-attempts")
        filename = group_dir / f"new-{attempt:06d}.json"
        policy_i = attempt % len(policies)
        if filename.exists():
            added_traces, added_pairs = _load_group(filename)
        else:
            added_traces, added_pairs = collect_pairs(
                store,
                dataset_id=dataset_id,
                context=config.context,
                groups=1,
                prefix_lengths=depths,
                horizon=config.horizon,
                seed_base=seed_base + 100000 + attempt * 10,
                max_candidates=config.max_candidates,
                policy=policies[policy_i],
                policy_source=policy_sources[policy_i],
            )
            _save_group(filename, added_traces, added_pairs, source="new-prefix", attempt=attempt)
        attempt += 1
        lineage = added_traces[0].lineage_id
        if lineage in lineages:
            print(f"skip existing prefix at attempt {attempt}", flush=True)
            continue
        if len(added_pairs) != len(depths):
            raise ValueError("incomplete new prefix group")
        lineages.add(lineage)
        for t in added_traces:
            traces.setdefault(t.trace_id, t)
        pairs.extend(added_pairs)
        print(
            f"complete anchor groups {len(lineages)}/{target_groups} pairs={len(pairs)}", flush=True
        )
    used = {p[k] for p in pairs for k in ("a", "b")}
    selected = [traces[k] for k in sorted(used)]
    pairs.sort(key=lambda p: (p["lineage_id"], p["prefix_length"]))
    validate_corpus(selected, pairs)
    if len(pairs) != target_groups * len(depths):
        raise ValueError("completion does not meet target pair count")
    if len({(p["lineage_id"], p["prefix_length"]) for p in pairs}) != len(pairs):
        raise ValueError("duplicate lineage/depth pair")
    for split in ("train", "validation", "test"):
        if target_groups >= 50 and not any(p["split"] == split for p in pairs):
            raise ValueError(f"missing {split} split")
    staging = output / (".pool-building-" + uuid4().hex)
    with publication(staging) as path:
        write_jsonl(path / "traces.jsonl", selected)
        write_jsonl(path / "pairs.jsonl", pairs)
        write_json(
            path / "manifest.json",
            {
                "kind": "grade-pool-v1",
                "dataset_id": dataset_id,
                "dataset_identity": identity,
                "config": config.model_dump(mode="json"),
                "anchor_length": min(depths),
                "prefix_lengths": depths,
                "unique_traces": len(selected),
                "pairs": len(pairs),
                "lineages": len(lineages),
                "split_pairs": dict(Counter(p["split"] for p in pairs)),
                "reused_pairs": len(original_pairs),
                "completed_old_branches": len(pending),
                "new_anchor_groups": target_groups - manifest["reused_anchor_groups"],
                "new_anchor_attempts": attempt,
                "reuse_sha256": protocol["reuse_sha256"],
                "protocol_sha256": digest(protocol),
            },
        )
    staging.replace(final)
    print(f"REUSE_COMPLETION_DONE: {final}", flush=True)
