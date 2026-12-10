

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from itertools import combinations

import numpy as np

from kreda.contracts import Session
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.collection import validate_corpus
from kreda.rl.data import split_for, trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.evidence import EvidenceExtractor
from kreda.rl.io import digest, file_hash, publication, read_jsonl, write_json, write_jsonl


class _ReplayEnv(GalaxyEDAEnv):
    def _observation(self):
        
        return np.zeros(self.observation_space.shape, dtype=np.float32)


class _ReplayEvidence(EvidenceExtractor):
    def __init__(self, store):
        super().__init__(store)
        self.relative_cache = OrderedDict()

    def relative_region(self, candidate, source, seen):
        key = (candidate.signature, source.signature if source is not None else None)
        if key not in self.relative_cache:
            self.relative_cache[key] = super().relative_region(candidate, source, set())
            if len(self.relative_cache) > self.capacity:
                self.relative_cache.popitem(last=False)
        self.relative_cache.move_to_end(key)
        result = self.relative_cache[key]
        return result.model_copy(update={"previously_seen": result.region_id in seen})


def audit_environment(store, config):
    env = EvidenceEnv(
        _ReplayEnv(
            store, max_steps=config.horizon, max_candidates=config.max_candidates, allow_stop=False
        ),
        context=config.context,
    )
    env.extractor = _ReplayEvidence(store)
    return env


def replay_one(env, session, *, dataset_id, anchor_length=5):
    if (
        session.dataset != "galaxy"
        or session.environment_version != "0.2.0"
        or len(session.steps) != env.unwrapped.max_steps
        or session.termination_reason != "budget"
    ):
        raise ValueError("incompatible dataset/environment/horizon/termination")
    env.reset(seed=session.seed)
    for i, expected in enumerate(session.steps):
        if (
            expected.step_index != i
            or expected.terminated
            or expected.truncated != (i == len(session.steps) - 1)
        ):
            raise ValueError(f"invalid step order/termination at step {i}")
        action = env.unwrapped.action_catalog.encode(expected.action)
        _, _, _, _, info = env.step(action)
        if (
            info["outcome"] != expected.outcome
            or info["row_counts"] != expected.result.row_counts
            or len(env.unwrapped.candidates) != expected.result.candidate_count
        ):
            raise ValueError(f"legacy replay mismatch at step {i}")
    anchor = [s.action.model_dump(mode="json") for s in env.steps[:anchor_length]]
    lineage = digest({"dataset": dataset_id, "context": env.context, "anchor": anchor})
    return trace_from_env(
        env,
        dataset_id=dataset_id,
        seed=session.seed,
        lineage_id=lineage,
        split=split_for(lineage),
        policy_source=session.policy_checkpoint or session.policy_type,
    )


def make_pair(a, b, depth):
    if a.trace_id == b.trace_id or a.steps[:depth] != b.steps[:depth]:
        raise ValueError("pair must have a shared executed prefix and distinct traces")
    if a.steps[depth].action == b.steps[depth].action:
        raise ValueError("continuations must diverge immediately after the prefix")
    a, b = sorted((a, b), key=lambda t: t.trace_id)
    return {
        "pair_id": digest({"a": a.trace_id, "b": b.trace_id, "prefix_length": depth}),
        "a": a.trace_id,
        "b": b.trace_id,
        "prefix_length": depth,
        "lineage_id": a.lineage_id,
        "split": a.split,
    }


def all_candidate_pairs(traces, depths):
    result = []
    for depth in depths:
        by_prefix = defaultdict(list)
        for t in traces:
            key = (t.lineage_id, digest([s.model_dump(mode="json") for s in t.steps[:depth]]))
            by_prefix[key].append(t)
        for group in by_prefix.values():
            for a, b in combinations(group, 2):
                if a.steps[depth].action != b.steps[depth].action:
                    result.append(make_pair(a, b, depth))
    return sorted(result, key=lambda p: p["pair_id"])


def build_reuse_plan(traces, prefix_lengths, *, target_groups=500):
    depths = sorted(set(prefix_lengths))
    if not traces or not depths or min(depths) < 1 or max(depths) >= traces[0].horizon:
        raise ValueError("nonempty corpus and valid prefix lengths required")
    unique = {}
    for t in traces:
        if t.split == "evaluation":
            raise ValueError("evaluation traces cannot enter reuse training")
        anchor = [s.action.model_dump(mode="json") for s in t.steps[: depths[0]]]
        lineage = digest({"dataset": t.dataset_id, "context": t.context, "anchor": anchor})
        t = t.model_copy(
            update={"lineage_id": lineage, "split": split_for(lineage), "prefix_length": 0}
        )
        unique.setdefault(t.trace_id, t)
    kept = sorted(unique.values(), key=lambda t: t.trace_id)
    validate_corpus(kept, [])
    groups = defaultdict(list)
    for t in kept:
        groups[t.lineage_id].append(t)
    if target_groups < len(groups):
        raise ValueError("target_groups must include all reusable anchor groups")
    pairs, pending, candidates = [], [], Counter()
    for lineage, group in sorted(groups.items()):
        for depth in depths:
            by_prefix = defaultdict(list)
            for t in group:
                by_prefix[digest([s.model_dump(mode="json") for s in t.steps[:depth]])].append(t)
            options = []
            for subset in by_prefix.values():
                for a, b in combinations(subset, 2):
                    if a.steps[depth].action != b.steps[depth].action:
                        options.append(make_pair(a, b, depth))
            candidates[depth] += len(options)
            if options:
                pairs.append(min(options, key=lambda p: p["pair_id"]))
            else:
                pending.append(
                    {
                        "lineage_id": lineage,
                        "prefix_length": depth,
                        "base_trace_id": group[0].trace_id,
                        "split": group[0].split,
                    }
                )
    validate_corpus(kept, pairs)
    stats = {
        "selection": "one pair per anchor lineage per depth; immediate action divergence",
        "target_anchor_groups": target_groups,
        "target_pairs": target_groups * len(depths),
        "unique_traces": len(kept),
        "reused_anchor_groups": len(groups),
        "reused_pairs": len(pairs),
        "pending_old_branches": len(pending),
        "new_anchor_groups_needed": target_groups - len(groups),
        "new_pairs_needed": target_groups * len(depths) - len(pairs),
        "new_traces_planned": len(pending) + (target_groups - len(groups)) * len(depths) * 2,
        "candidate_pairs_by_depth": {str(d): candidates[d] for d in depths},
        "reused_pairs_by_depth": {
            str(d): sum(p["prefix_length"] == d for p in pairs) for d in depths
        },
        "missing_pairs_by_depth": {
            str(d): target_groups - sum(p["prefix_length"] == d for p in pairs) for d in depths
        },
        "anchor_splits": dict(Counter(group[0].split for group in groups.values())),
        "pair_splits": dict(Counter(p["split"] for p in pairs)),
    }
    return kept, pairs, pending, stats


def audit_reuse(
    config,
    store,
    dataset_id,
    identity,
    sessions_path,
    output,
    *,
    prefix_lengths=(5, 10),
    target_groups=500,
):
    depths = sorted(set(prefix_lengths))
    if not depths or min(depths) < 1 or max(depths) >= config.horizon:
        raise ValueError("invalid prefix lengths")
    rows = read_jsonl(sessions_path)
    env = audit_environment(store, config)
    traces, kept_sources, audit, rejected = [], {}, [], []
    for i, row in enumerate(rows):
        raw = row.get("session", row)
        source_id = raw.get("session_id", f"row-{i}")
        try:
            session = Session.model_validate(raw)
            trace = replay_one(env, session, dataset_id=dataset_id, anchor_length=depths[0])
            trace = trace.model_copy(
                update={"policy_source": row.get("policy_variant", trace.policy_source)}
            )
        except (ValueError, IndexError, KeyError) as error:
            rejected.append({"source_session_id": source_id, "reason": str(error)})
        else:
            traces.append(trace)
            kept_sources.setdefault(trace.trace_id, row)
            audit.append(
                {
                    "source_session_id": source_id,
                    "trace_id": trace.trace_id,
                    "source_policy": trace.policy_source,
                }
            )
        if (i + 1) % 5 == 0 or i + 1 == len(rows):
            print(
                f"replay {i + 1}/{len(rows)} valid={len(traces)} rejected={len(rejected)}",
                flush=True,
            )
    env.close()
    kept, pairs, pending, stats = build_reuse_plan(traces, depths, target_groups=target_groups)
    with publication(output) as path:
        write_jsonl(path / "traces.jsonl", kept)
        write_jsonl(path / "pairs.jsonl", pairs)
        write_jsonl(path / "supplementary_pairs.jsonl", all_candidate_pairs(kept, depths))
        write_jsonl(path / "pending.jsonl", pending)
        write_jsonl(
            path / "retained_source_sessions.jsonl", [kept_sources[t.trace_id] for t in kept]
        )
        write_jsonl(path / "source_mapping.jsonl", audit)
        write_jsonl(path / "rejected.jsonl", rejected)
        write_json(
            path / "manifest.json",
            {
                "kind": "grade-reuse-v1",
                "dataset_id": dataset_id,
                "dataset_identity": identity,
                "config": config.model_dump(mode="json"),
                "anchor_length": depths[0],
                "prefix_lengths": depths,
                "source_sha256": file_hash(sessions_path),
                "source_sessions": len(rows),
                "replay_passed": len(traces),
                "replay_rejected": len(rejected),
                "duplicate_traces": len(traces) - len(kept),
                "old_labels_imported": 0,
                "label_reason": "Old eda-behavior-v0 judgments lack current evidence/continuation protocol",
                **stats,
            },
        )
    return stats
