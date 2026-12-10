from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from contextlib import contextmanager
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter, process_time


MODES = ("independent", "prefix", "prefix-exact")
ARMS = ("recovered", "kreda-feedback", "fixed", "ppo-feedback")


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(canonical(data) + b"\n")
    os.replace(tmp, path)


def workload(source):
    source = Path(source)
    lines = (source / "sessions.jsonl").read_bytes()
    index = [json.loads(s) for s in lines.splitlines()]
    group = {(s["condition"], s["policy_seed"]): s for s in index if s["episode_index"] == 0}
    if len(index) != 400 or len({s["session_key"] for s in index}) != 400 or set(group) != {(a, i) for a in ARMS for i in range(5)}:
        raise ValueError("wrong input session index")
    task = {}
    rows = []
    for key, s in sorted(group.items()):
        with (source / s["trace_file"]).open(encoding="utf-8") as f:
            tr = json.loads(next(line for n, line in enumerate(f, 1) if n == s["line"]))
        signature = digest({k:tr[k] for k in ("schema_version", "dataset_id", "context", "root", "steps")})
        if signature != s["evidence_sha256"] or tr["trace_id"] != s["trace_id"] or tr["seed"] != s["rollout_seed"]:
            raise ValueError(f"archived trace mismatch: {key}")
        if tr["allow_stop"] or tr["split"] != "evaluation" or tr["horizon"] != len(tr["steps"]) or tr["horizon"] != 20:
            raise ValueError("incompatible scientific trace")
        common = {k:tr[k] for k in ("dataset_id", "context", "max_candidates", "horizon")}
        if task and task != common:
            raise ValueError("inconsistent task")
        task = common
        rows.append({"id":s["session_key"], "seed":tr["seed"], "root":tr["root"],
                     "steps":tr["steps"], "evidence_sha256":signature})
    return {**task, "rows":rows, "selection":"episode 0 of each frozen condition and policy seed",
            "session_index_sha256":hashlib.sha256(lines).hexdigest()}


def build_replay_workload(source_eval_output, target_path):
    task = workload(source_eval_output)
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(canonical(task), compresslevel=6, mtime=0))
    return len(task["rows"])


def frozen(base):
    import importlib
    src = (Path(base) / "code" / "src").resolve()
    sys.path.insert(0, str(src))
    mods = [importlib.import_module("grade." + k) for k in
            ("rl.environment", "envs.galaxy_env", "contracts", "rl.config")]
    if not all(Path(m.__file__).resolve().is_relative_to(src) for m in mods):
        raise RuntimeError("wrong frozen scientific code")
    return mods[0].EvidenceEnv, mods[1].GalaxyEDAEnv, mods[2].EDAAction, mods[3].load_store


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(i, j) for i, j in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


@contextmanager
def meter(store, reuse, counts):
    candidates = OrderedDict()
    histograms = OrderedDict()
    size = 0
    stack = 0
    names = ("facet", "neighbors", "supersets", "distribution", "_candidate", "bin_counts")
    originals = {k:getattr(store,k) for k in names}
    saved = {k:store.__dict__[k] for k in names if k in store.__dict__}

    def wrap(name):
        original = originals[name]
        def call(*args, **kwargs):
            nonlocal size, stack
            outer = stack == 0
            start = perf_counter() if outer else None
            stack += 1
            try:
                if name == "_candidate":
                    key = tuple(sorted((p.column,p.bin_index) for p in args[0]))
                    if reuse and key in candidates:
                        counts["exact_candidate_hits"] += 1
                        candidates.move_to_end(key)
                        return candidates[key]
                    result = original(*args,**kwargs)
                    counts["candidate_materializations"] += 1
                    counts["scanned_candidate_predicate_cells"] += len(store._frame) * len(key)
                    if reuse and result.row_indices.nbytes <= 134217728:
                        candidates[key] = result
                        size += result.row_indices.nbytes
                        while size > 134217728 or len(candidates)>4096:
                            size -= candidates.popitem(last=False)[1].row_indices.nbytes
                    return result
                if name == "bin_counts":
                    key = (args[0].signature, args[1])
                    if reuse and key in histograms:
                        counts["exact_aggregate_hits"] += 1
                        histograms.move_to_end(key)
                        return histograms[key]
                    result = original(*args, **kwargs)
                    counts["histograms_computed"] += 1
                    counts["histogram_input_rows"] += args[0].row_count
                    if reuse:
                        histograms[key] = result
                        if len(histograms)>4096:
                            histograms.popitem(last=False)
                    return result
                return original(*args, **kwargs)
            finally:
                stack -= 1
                if outer:
                    counts["timed_store_call_seconds"] += perf_counter() - start
        return call

    try:
        for k in names:
            setattr(store,k,wrap(k))
        yield
    finally:
        for k in names:
            if k in saved:
                setattr(store,k,saved[k])
            else:
                delattr(store,k)


def run_arm(api, store, task, mode):
    if mode not in MODES:
        raise ValueError("unsupported mode")
    env_class, raw_class, action_type, _ = api
    raw = raw_class(store, max_steps=task["horizon"], max_candidates=task["max_candidates"], allow_stop=False)
    compiled = []
    popular = Counter()
    for row in task["rows"]:
        path = tuple(raw.action_catalog.encode(action_type.model_validate(s["action"])) for s in row["steps"])
        if len(path) != task["horizon"]:
            raise ValueError("partial workload")
        compiled.append(path)
        popular.update(path[:i] for i in range(1,len(path)+1))
    cache = {}
    counts = Counter({k:0 for k in ("verified_steps","executed_env_steps","prefix_hits","exact_candidate_hits",
          "exact_aggregate_hits","candidate_materializations","scanned_candidate_predicate_cells",
          "histograms_computed","histogram_input_rows","timed_store_call_seconds")})
    verify_seconds = 0.
    verified = hashlib.sha256()
    start, cpu = perf_counter(), process_time()
    with meter(store, mode == "prefix-exact", counts):
        env = env_class(raw,context=task["context"])
        for row,path in zip(task["rows"],compiled):
            env.reset(seed=row["seed"])
            env.extractor.cache.clear()
            check = perf_counter()
            if not same(env.root.model_dump(mode="json"),row["root"]):
                raise ValueError(f"root evidence mismatch: {row['id']}")
            verify_seconds += perf_counter()-check
            for i,action in enumerate(path,1):
                key = path[:i]
                if mode != "independent" and key in cache:
                    state, evidence, seen, term = cache[key]
                    raw.candidates = list(state)
                    raw.step_index = i
                    env.steps.append(evidence)
                    env.seen = set(seen)
                    counts["prefix_hits"] += 1
                else:
                    _, _, terminated, truncated, _ = env.step(action)
                    term = terminated or truncated
                    evidence = env.steps[-1]
                    counts["executed_env_steps"] += 1
                    if mode != "independent" and popular[key]>1:
                        cache[key] = (tuple(raw.candidates),evidence,frozenset(env.seen),term)
                check = perf_counter()
                value = evidence.model_dump(mode="json")
                if not same(value,row["steps"][i-1]) or term != (i == len(path)):
                    raise ValueError(f"step evidence mismatch: {row['id']}:{i}")
                verified.update(canonical(value))
                counts["verified_steps"] += 1
                verify_seconds += perf_counter()-check
        env.close()
    total = perf_counter()-start
    return dict(counts, wall_seconds=total, cpu_seconds=process_time()-cpu,
                checking_seconds=verify_seconds, replay_wall_excluding_checks_seconds=total-verify_seconds,
                evidence_sha256=verified.hexdigest(), mode=mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.root.resolve()/"base"
    path = args.root/"replay-workload.json.gz"
    task = json.loads(gzip.decompress(path.read_bytes()))
    api = frozen(base)
    config, store, dataset_id, _ = api[-1](base/"configs/kreda/galaxy.yaml")
    if (dataset_id,config.context,config.horizon,config.max_candidates) != tuple(task[k] for k in ("dataset_id","context","horizon","max_candidates")):
        raise ValueError("workload does not match frozen Galaxy snapshot")
    binding = {"workload_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
               "dataset_id":dataset_id,"runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    results = []
    for rep in range(3):
        for mode in MODES[rep:] + MODES[:rep]:
            receipt = args.output/f"trial-{rep}-{mode}.json"
            if receipt.exists():
                r = json.loads(receipt.read_bytes())
                if r["binding"] != binding or r["repeat"] != rep or r["mode"] != mode or r["verified_steps"] != len(task["rows"])*task["horizon"]:
                    raise ValueError("replay receipt mismatch")
            else:
                print(f"REPLAY | repeat={rep+1}/3 | mode={mode}",flush=True)
                gc.collect()
                r = dict(run_arm(api,store,task,mode),binding=binding,repeat=rep)
                write(receipt,r)
            results.append(r)
    if len({r["evidence_sha256"] for r in results}) != 1:
        raise ValueError("replayed evidence differs between arms or trials")
    medians = {m:statistics.median(r["replay_wall_excluding_checks_seconds"] for r in results if r["mode"]==m) for m in MODES}
    out = {"state":"COMPLETE","binding":binding,"rows":len(task["rows"]),"logical_steps_per_trial":len(task["rows"])*task["horizon"],
           "trials":results,"median_replay_seconds":medians,"speedup_vs_independent":{m:medians["independent"]/v for m,v in medians.items()},
           "scope":"Frozen Galaxy in-memory operator, observation and evidence replay, excluding artifact checks and data loading; not training time or disk I/O. Store timing sums outer instrumented calls only; candidate cells are actual dense predicate comparisons. Native per-session evidence cache active in all arms; additional reuse is exact candidate sets and exact per-region histograms, not coarser aggregate rewrites."}
    write(args.output/"summary.json",out)
    print(f"REPLAY_COMPLETE | {args.output}",flush=True)


if __name__ == "__main__":
    main()
