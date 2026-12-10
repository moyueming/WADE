import gzip
import hashlib
import json
import os
import sys
import tarfile
from collections import Counter
from pathlib import Path
from time import monotonic

from kreda.rl.io import file_hash, write_json
from kreda.rl.learning import FrozenEvidenceModel, fit_potential, fit_reward
from kreda.rl.schema import Trace
from run import validate
from transition import ARCHIVE, CK, HERE, LABELS, PARENT, binding, checked_parent, need, read, selected


def corpus(archive, labels):
    need(file_hash(archive) == ARCHIVE and file_hash(labels) == LABELS, "unexpected archive or labels")
    doc = read(labels)
    need(doc["checkpoint_sha256"] == CK and doc["archive_sha256"] == ARCHIVE, "wrong label source")
    traces, pairs, targets = [], [], []
    with tarfile.open(archive) as tar:
        schedule = json.load(tar.extractfile("schedule.json"))
        complete = json.load(tar.extractfile("complete.json"))
        need(schedule["seal"]["protocol"] == PARENT and schedule["seal"]["checkpoint_sha256"] == CK,
             "wrong collection policy")
        need(len(doc["pairs"]) == len(schedule["slots"]) == len(complete["hashes"]) == 1000, "wrong coverage")
        for i, (s, lab) in enumerate(zip(schedule["slots"], doc["pairs"], strict=True)):
            raw = tar.extractfile(f"pair-{i:03d}.json.gz").read()
            need(lab["sha256"] == complete["hashes"][str(i)] == hashlib.sha256(raw).hexdigest() and
                 lab["slot"] == s and s["slot"] == i and lab["pair"] == f"refresh-016-{i:03}", "slot mismatch")
            if not selected(lab):
                continue
            row = json.loads(gzip.decompress(raw))
            records = {r["index"]:r["record"] for r in row["lineages"]}
            need(row["selection"] == s and list(records) == s["sources"], "branch selection mismatch")
            ids = []
            for idx, b in s["branches"]:
                r = records[idx]
                seed = r["lineage_seed"]
                branch = r["branches"][b]
                need(seed == 8100000+100*idx and r["prefix_length"] == s["depth"] and
                     [d["step"] for d in branch] == list(range(1,21)), "bad lineage or decision sequence")
                steps = []
                for d in branch:
                    e = d["evidence"]
                    if e is None:
                        need(d["outcome"] == "invalid_output", "missing evidence")
                    else:
                        need(e["step_index"] == len(steps) and e["outcome"] == d["outcome"], "bad evidence index")
                        steps.append(dict(e, step_index=d["step"]-1))
                tid = f"{seed}-branch-{b}"
                traces.append(Trace(trace_id=tid, dataset_id="galaxy", context=r["context"], root=r["root"],
                                    histogram_edges=schedule["histogram_edges"], steps=steps, seed=seed, horizon=20,
                                    max_candidates=10, lineage_id=str(seed), split=s["split"], prefix_length=s["depth"],
                                    policy_source=schedule["policy"]))
                ids.append(tid)
            pairs.append(dict(pair_id=lab["pair"], a=ids[0], b=ids[1], split=s["split"],
                              kind="shared_prefix" if len(records)==1 else "cross_prefix"))
            targets.append(dict(pair_id=lab["pair"],target=float(lab["accepted_side"]=="a")))
    need(Counter(p["split"] for p in pairs) == {"train":690,"validation":118}, "fit counts changed")
    validate(traces,pairs)
    return traces,pairs,targets


def main():
    from feedback import provenance
    start = monotonic()
    checked_parent(Path("/phase"))
    meta = binding()
    need(file_hash(HERE/"cross-split-audit.json") == read(HERE/"fit-exclusions.json")["audit_sha256"],
         "audit file changed")
    traces,pairs,targets = corpus(Path("/inputs/pairs.tar"), HERE/"refresh-labels-016-1000-v1.json")
    print("FIT_INPUT_OK train=690 validation=118 test_used=0", flush=True)
    out = Path("/out/refreshed-feedback")
    out.mkdir(exist_ok=False)
    opts = dict(epochs=100,seed=0,threads=2,progress=True,evaluate_test=False,corpus_validator=validate)
    t = monotonic()
    fit_reward(traces,pairs,targets,out/"reward",**opts)
    reward_seconds = monotonic()-t
    t = monotonic()
    fit_potential(traces,out/"reward",out/"potential",**opts)
    potential_seconds = monotonic()-t
    FrozenEvidenceModel.load(out/"potential",reward_path=out/"reward")
    meta.update(schema="kreda-llm-feedback-v1",base_model="Qwen3.5-9B",split="training-only",
                supervision_seeds=sorted({x.seed for x in traces if x.split=="train"}),
                validation_seeds=sorted({x.seed for x in traces if x.split=="validation"}),
                reward_sha256=file_hash(out/"reward/files.json"),potential_sha256=file_hash(out/"potential/files.json"),
                image=os.environ["GRPO_IMAGE"],reward_seconds=reward_seconds,potential_seconds=potential_seconds,
                wall_seconds=monotonic()-start)
    write_json(out/"provenance.json",meta)
    provenance(out)
    for kind in ("reward","potential"):
        print(kind.upper()+"_VALIDATION", read(out/kind/"metrics.json")["splits"]["validation"], flush=True)
    print("REFRESH_FIT_OK train=690 validation=118 test_used=0",flush=True)


if __name__ == "__main__":
    main()
