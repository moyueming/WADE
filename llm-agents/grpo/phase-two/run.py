import argparse
import gzip
import hashlib
import json
import os
import tarfile
from collections import Counter
from pathlib import Path
from time import monotonic

from kreda.rl.io import digest, file_hash, write_json
from kreda.rl.learning import FrozenEvidenceModel, fit_potential, fit_reward
from kreda.rl.schema import Trace


LABEL_HASH = "68efc7b05227c904140be0d9ea251bb0a7ed804dd547fea9d03d8cba4cf09c83"
ARCHIVE_HASH = "f1ac555729fba770cd1afde929b2667f76f586cf05b4ad9f8e43c878b8c320d1"
EXPANDED_HASHES = ("197c47dcb9af193fc2ff8c93bd0bc08fd2143d469e9d2d8e44e99a6a4475e941",
                   "0eb042c279c17ad38537f81183bc57164e90643b62819174d23db9a0f7e2cef8")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def validate(traces, pairs):
    index, lineages, histories = {}, {}, {}
    for t in traces:
        need(t.split in ("train", "validation") and t.trace_id not in index
             and lineages.setdefault(t.lineage_id, t.split) == t.split, "split or duplicate id")
        steps = [s.step_index for s in t.steps]
        need(steps == sorted(set(steps)) and steps and steps[-1] < t.horizon == 20, "invalid decision positions")
        for history in ([s for s in t.steps if s.step_index < t.prefix_length], t.steps):
            key = digest([s.model_dump(mode="json") for s in history])
            need(histories.setdefault(key, t.split) == t.split, "executed history crosses split")
        index[t.trace_id] = t
    for p in pairs:
        a,b = index[p["a"]], index[p["b"]]
        need(a.split == b.split == p["split"] and a.root == b.root and a.context == b.context
             and a.prefix_length == b.prefix_length and a.trace_id != b.trace_id, "incompatible branches")
        same = a.lineage_id == b.lineage_id
        prefix = lambda t: [s for s in t.steps if s.step_index < t.prefix_length]
        need(same == (p["kind"] == "shared_prefix") and (prefix(a) == prefix(b)) == same, "prefix mismatch")


def corpus(archive, labels, *, expanded=False):
    lh, ah = EXPANDED_HASHES if expanded else (LABEL_HASH, ARCHIVE_HASH)
    need(file_hash(labels) == lh and file_hash(archive) == ah, "handoff hash mismatch")
    doc = json.loads(labels.read_bytes())
    gate = (len(doc["pairs"]) == 1000 and doc["accepted_by_split"] == {"train":607,"validation":100,"test":98}
            if expanded else doc["fit_floor_passed"] is True)
    need(doc["archive_sha256"] == ah and gate
         and doc["model"] == "gpt-6.2-sol" and doc["effort"] == "medium", "supervision mismatch")
    traces, pairs, targets = [], [], []
    with tarfile.open(archive) as tar:
        for lab in doc["pairs"]:
            s = lab["slot"]
            i, side = s["slot"], lab["accepted_side"]
            if s["split"] == "test" or side is None:
                continue
            raw = tar.extractfile(f"pair-{i:03d}.json.gz").read()
            need(hashlib.sha256(raw).hexdigest() == lab["sha256"] and side in ("a","b"), "input binding mismatch")
            row = json.loads(gzip.decompress(raw))
            if i == 0:
                edges = row["histogram_edges"]
                records = {100:row}
            else:
                need(row["selection"] == s, "branch schedule mismatch")
                records = {l["index"]:l["record"] for l in row["lineages"]}
            ids = []
            for idx, b in s["branches"]:
                r = records[idx]
                branch = r["branches"][b]
                need([x["step"] for x in branch] == list(range(1,21)) and r["prefix_length"] == s["depth"],
                     "incomplete rollout")
                evidence = []
                for decision in branch:
                    e = decision["evidence"]
                    if e is None:
                        need(decision["outcome"] == "invalid_output", "missing evidence")
                    else:
                        need(e["step_index"] == len(evidence) and e["outcome"] == decision["outcome"], "execution index")
                        evidence.append(dict(e, step_index=decision["step"]-1))
                seed = r["lineage_seed"]
                need(seed == 8100000+100*idx, "lineage seed mismatch")
                tid = f"{seed}-branch-{b}"
                traces.append(Trace(trace_id=tid, dataset_id="galaxy", context=r["context"], root=r["root"],
                                    histogram_edges=edges, steps=evidence, seed=seed, horizon=20,
                                    max_candidates=10, lineage_id=str(seed), split=s["split"], prefix_length=s["depth"],
                                    policy_source="original-qwen35-9b"))
                ids.append(tid)
            pairs.append(dict(pair_id=lab["pair"], a=ids[0], b=ids[1], split=s["split"],
                              kind="shared_prefix" if len(records)==1 else "cross_prefix"))
            targets.append(dict(pair_id=lab["pair"], target=float(side=="a")))
    counts = {"train":607,"validation":100} if expanded else {"train":62,"validation":11}
    need(Counter(p["split"] for p in pairs)==counts, "unexpected fit counts")
    validate(traces, pairs)
    return traces,pairs,targets


def main():
    from feedback import provenance
    p = argparse.ArgumentParser()
    for arg in ("archive","labels","out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--expanded", action="store_true")
    a = p.parse_args()
    start = monotonic()
    traces,pairs,targets = corpus(a.archive, a.labels, expanded=a.expanded)
    counts = Counter(p["split"] for p in pairs)
    lh, ah = EXPANDED_HASHES if a.expanded else (LABEL_HASH, ARCHIVE_HASH)
    print(f"FIT_INPUT_OK train={counts['train']} validation={counts['validation']} test_used=0", flush=True)
    output = a.out/("smoke-only" if a.smoke else "initial-feedback")
    output.mkdir(exist_ok=False, parents=True)
    reward, potential = output/"reward", output/"potential"
    opts = dict(epochs=1 if a.smoke else 100, seed=0, evaluate_test=False, progress=True,
                corpus_validator=validate, threads=2)
    rstart = monotonic()
    fit_reward(traces, pairs, targets, reward, **opts)
    rtime = monotonic()-rstart
    print("REWARD_FIT_OK", flush=True)
    pstart = monotonic()
    fit_potential(traces, reward, potential, **opts)
    ptime = monotonic()-pstart
    FrozenEvidenceModel.load(potential, reward_path=reward)
    meta = dict(schema="kreda-llm-feedback-v1", stage="smoke" if a.smoke else "initial",
                base_model="Qwen3.5-9B", split="training-only", labels_sha256=lh, archive_sha256=ah,
                supervision_seeds=sorted({t.seed for t in traces if t.split=="train"}),
                validation_seeds=sorted({t.seed for t in traces if t.split=="validation"}),
                reward_sha256=file_hash(reward/"files.json"), potential_sha256=file_hash(potential/"files.json"),
                image=os.environ.get("FIT_IMAGE"), reward_seconds=rtime, potential_seconds=ptime,
                wall_seconds=monotonic()-start, fit_pairs=counts["train"], validation_pairs=counts["validation"], test_used=0)
    write_json(output/"provenance.json", meta)
    provenance(output)
    for kind in ("reward","potential"):
        metrics = json.loads((output/kind/"metrics.json").read_bytes())["splits"]["validation"]
        print(kind.upper()+"_VALIDATION", json.dumps(metrics), flush=True)
    print("SMOKE_ONLY_OK" if a.smoke else "INITIAL_FEEDBACK_OK", "output="+str(output), flush=True)


if __name__ == "__main__":
    main()
