from __future__ import annotations

import numpy as np

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.data import split_for, trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import digest


def choose_action(env, rng, policy=None, exclude=None):
    mask = env.action_masks().copy()
    if exclude is not None:
        mask[exclude] = False
    valid = np.flatnonzero(mask)
    if not len(valid):
        raise ValueError("no alternative executable action for continuation")
    if policy is None:
        return int(rng.choice(valid))
    action, _ = policy.predict(env.unwrapped._observation(), action_masks=mask, deterministic=False)
    return int(action)


def collect_pairs(
    store,
    *,
    dataset_id,
    context,
    groups,
    prefix_lengths,
    horizon=20,
    seed_base=20000,
    max_candidates=10,
    policy=None,
    policy_source="random",
    raw_traces=None,
):
    depths = sorted(set(prefix_lengths))
    if groups < 1 or not depths or depths[0] < 1 or depths[-1] >= horizon:
        raise ValueError("require groups>0 and 1 <= prefix lengths < horizon")
    env = EvidenceEnv(
        GalaxyEDAEnv(store, max_steps=horizon, max_candidates=max_candidates, allow_stop=False),
        context=context,
    )
    traces, pairs = {}, {}
    for group in range(groups):
        seed = seed_base + group
        rng = np.random.default_rng(seed)
        if policy is not None:
            policy.set_random_seed(seed)
        env.reset(seed=seed)
        prefix_actions = []
        for _ in range(depths[-1]):
            action = choose_action(env, rng, policy)
            prefix_actions.append(action)
            env.step(action)
        
        anchor = [step.action.model_dump(mode="json") for step in env.steps[: depths[0]]]
        lineage = digest({"dataset": dataset_id, "context": context, "anchor": anchor})
        split = split_for(lineage)
        for depth in depths:
            branches = []
            first = None
            for branch in range(2):
                branch_seed = seed_base + 1_000_000 + group * 1000 + depth * 2 + branch
                rng = np.random.default_rng(branch_seed)
                if policy is not None:
                    policy.set_random_seed(branch_seed)
                env.reset(seed=seed)
                for action in prefix_actions[:depth]:
                    env.step(action)
                for t in range(depth, horizon):
                    exclude = first if branch == 1 and t == depth else None
                    if raw_traces is not None and np.count_nonzero(env.action_masks()) == 1:
                        exclude = None
                    action = choose_action(env, rng, policy, exclude=exclude)
                    if branch == 0 and t == depth:
                        first = action
                    env.step(action)
                trace = trace_from_env(
                    env,
                    dataset_id=dataset_id,
                    seed=branch_seed,
                    lineage_id=lineage,
                    split=split,
                    prefix_length=depth,
                    policy_source=policy_source,
                )
                if raw_traces is not None:
                    raw_traces.append(trace)
                traces.setdefault(trace.trace_id, trace)
                branches.append(trace)
            a, b = branches
            if a.trace_id == b.trace_id:
                continue
            pair_id = digest({"a": a.trace_id, "b": b.trace_id, "prefix_length": depth})
            pairs[pair_id] = {
                "pair_id": pair_id,
                "a": a.trace_id,
                "b": b.trace_id,
                "prefix_length": depth,
                "lineage_id": lineage,
                "split": split,
            }
    env.close()
    validate_corpus(list(traces.values()), list(pairs.values()))
    return list(traces.values()), list(pairs.values())


def calibration_pairs(traces, budget, seed=0):
    validate_corpus(traces, [])
    if budget < 0:
        raise ValueError("negative calibration budget")
    buckets = {}
    for tr in sorted(traces,key=lambda t:digest([seed,t.trace_id])):
        if tr.split=="train" and tr.prefix_length and len(tr.steps)==tr.horizon:
            buckets.setdefault((tr.policy_source,tr.prefix_length),{}).setdefault(tr.lineage_id,tr)
    result=[]
    for bucket in buckets.values():
        rows=list(bucket.values())
        for a,b in zip(rows[::2],rows[1::2]):
            if len(result)==budget:
                return result
            if a.steps[:a.prefix_length]==b.steps[:b.prefix_length]:
                continue
            result.append(dict(kind="cross_prefix",pair_id=digest(["cross_prefix",a.trace_id,b.trace_id]),
                               a=a.trace_id,b=b.trace_id,split="train",prefix_length=0))
    return result


def validate_corpus(traces, pairs):
    if not traces:
        raise ValueError("empty trace corpus")
    contexts = {
        (t.context, t.dataset_id, t.horizon, t.max_candidates, t.allow_stop) for t in traces
    }
    if len(contexts) != 1:
        raise ValueError(
            "one dataset/context/horizon/operator configuration per corpus is required"
        )
    index, lineages = {}, {}
    for trace in traces:
        if len(trace.steps) != trace.horizon and not (
            trace.allow_stop and trace.steps and trace.steps[-1].outcome == "stop"
        ):
            raise ValueError("trace is incomplete for its horizon")
        if trace.lineage_id in lineages and lineages[trace.lineage_id] != trace.split:
            raise ValueError("lineage crosses split boundary")
        lineages[trace.lineage_id] = trace.split
        if trace.trace_id in index:
            if index[trace.trace_id].split != trace.split:
                raise ValueError("trace crosses split boundary")
            raise ValueError("duplicate trace id")
        index[trace.trace_id] = trace
    pair_ids = set()
    prefix_splits = {}
    for pair in pairs:
        if pair["pair_id"] in pair_ids:
            raise ValueError("duplicate pair id")
        pair_ids.add(pair["pair_id"])
        a, b = index[pair["a"]], index[pair["b"]]
        depth = pair["prefix_length"]
        if not 0 <= depth < a.horizon or a.trace_id == b.trace_id:
            raise ValueError("invalid continuation pair")
        if pair.get("kind")=="cross_prefix":
            if not (depth==0 and a.split==b.split==pair["split"]=="train"
                    and a.lineage_id!=b.lineage_id and a.policy_source==b.policy_source
                    and a.prefix_length==b.prefix_length and a.prefix_length>0
                    and a.steps[:a.prefix_length]!=b.steps[:b.prefix_length]
                    and len(a.steps)==len(b.steps)==a.horizon and a.root==b.root):
                raise ValueError("invalid training calibration pair")
            continue
        if not a.split == b.split == pair["split"] or a.lineage_id != b.lineage_id:
            raise ValueError("pair crosses lineage/split boundary")
        if a.steps[:depth] != b.steps[:depth]:
            raise ValueError("pair does not share executed prefix")
        if depth:
            key = digest([s.model_dump(mode="json") for s in a.steps[:depth]])
            if key in prefix_splits and prefix_splits[key] != a.split:
                raise ValueError("shared prefix crosses split boundary")
            prefix_splits[key] = a.split
