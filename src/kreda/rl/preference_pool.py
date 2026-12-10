

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

from kreda.rl.collection import validate_corpus
from kreda.rl.io import file_hash, publication, read_jsonl, write_json, write_jsonl
from kreda.rl.judge_merge import _published, _unique_pairs
from kreda.rl.judge_revision import _json
from kreda.rl.schema import Trace


def export_preference_pool(judge, labels, output):
    judge, labels, output = (Path(p).resolve() for p in (judge, labels, output))
    if output.exists():
        raise FileExistsError(f"refusing to overwrite final dataset: {output}")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (judge, labels)):
        raise ValueError("output must be separate from input artifacts")
    _published(judge, {"manifest.json", "pairs.jsonl", "traces.jsonl"})
    _published(
        labels,
        {
            "manifest.json",
            "accepted.jsonl",
            "rejected.jsonl",
            "response_provenance.jsonl",
            "label_provenance.jsonl",
            "reviewed_pairs.jsonl",
        },
    )
    source_labels = _json(labels / "manifest.json")
    if source_labels.get("judge_sha256") != file_hash(judge / "files.json"):
        raise ValueError("labels belong to another session pool")
    accepted = read_jsonl(labels / "accepted.jsonl")
    ids = {r["pair_id"] for r in accepted}
    if (
        not ids
        or len(ids) != len(accepted)
        or any(
            set(r) != {"pair_id", "target"}
            or isinstance(r["target"], bool)
            or r["target"] not in (0.0, 1.0)
            for r in accepted
        )
    ):
        raise ValueError("unique binary pair labels required")
    all_pairs = read_jsonl(judge / "pairs.jsonl")
    if not ids <= _unique_pairs(all_pairs).keys():
        raise ValueError("unknown accepted pair")
    pairs = [p for p in all_pairs if p["pair_id"] in ids]
    trace_ids = {p[k] for p in pairs for k in ("a", "b")}
    traces = [r for r in read_jsonl(judge / "traces.jsonl") if r["trace_id"] in trace_ids]
    if {r["trace_id"] for r in traces} != trace_ids:
        raise ValueError("accepted session traces missing")
    validate_corpus([Trace.model_validate(r) for r in traces], pairs)
    result = {
        "version": "grade-preference-dataset-v1",
        "dataset_name": "KREDA preference dataset",
        "accepted_pairs": len(pairs),
        "unique_sessions": len(traces),
        "split_counts": dict(Counter(p["split"] for p in pairs)),
        "source_judge_sha256": file_hash(judge / "files.json"),
        "source_labels_sha256": file_hash(labels / "files.json"),
        "pool": "pool",
        "labels": "labels",
    }
    with publication(output) as root:
        with publication(root / "pool") as pool:
            write_jsonl(pool / "pairs.jsonl", pairs)
            write_jsonl(pool / "traces.jsonl", traces)
            write_json(
                pool / "manifest.json",
                {
                    "kind": "grade-accepted-pool-v1",
                    "pairs": len(pairs),
                    "anchor_length": _json(judge / "manifest.json").get("anchor_length"),
                    "split_counts": result["split_counts"],
                    "source_judge_sha256": result["source_judge_sha256"],
                },
            )
        with publication(root / "labels") as target:
            for name in (
                "accepted.jsonl",
                "rejected.jsonl",
                "response_provenance.jsonl",
                "label_provenance.jsonl",
                "reviewed_pairs.jsonl",
            ):
                shutil.copyfile(labels / name, target / name)
            write_json(
                target / "manifest.json",
                {
                    **source_labels,
                    "judge_sha256": file_hash(root / "pool" / "files.json"),
                    "source_judge_sha256": result["source_judge_sha256"],
                    "source_labels_sha256": result["source_labels_sha256"],
                },
            )
        write_json(
            root / "manifest.json",
            {
                **result,
                "pool_sha256": file_hash(root / "pool" / "files.json"),
                "labels_sha256": file_hash(root / "labels" / "files.json"),
            },
        )
    return result
