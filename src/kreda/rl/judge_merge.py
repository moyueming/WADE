

from __future__ import annotations

import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

from kreda.rl.io import (
    digest,
    file_hash,
    publication,
    read_jsonl,
    verify_publication,
    write_json,
    write_jsonl,
)
from kreda.rl.judge_revision import _classify, _combined, _index, _json


@contextmanager
def _locked(responses):
    lock = responses / "RUNNING.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        yield
    finally:
        lock.unlink()


def _published(path, required):
    verify_publication(path)
    if not required <= _json(path / "files.json").keys():
        raise ValueError(f"missing required publication hashes: {path}")


def _unique_pairs(pairs):
    indexed = {p["pair_id"]: p for p in pairs}
    if len(indexed) != len(pairs):
        raise ValueError("duplicate pair IDs")
    return indexed


def _recheck(judge, responses, *, base, low, pairs, tasks, rows, rejected, versions):
    _published(
        judge,
        {
            "manifest.json",
            "system_prompt.txt",
            "pairs.jsonl",
            "tasks.jsonl",
            "selection.jsonl",
            "low_protocol.json",
            "low_responses.jsonl",
        },
    )
    manifest = _json(judge / "manifest.json")
    version = manifest.get("version")
    if (
        version not in {"grade-high-recheck-v1", "grade-high-recheck-v2"}
        or manifest.get("rubric") != "rubric-v4"
    ):
        raise ValueError("expected independent rubric-v4 high recheck")
    prompt_hash = file_hash(base / "system_prompt.txt")
    if (
        manifest.get("source_judge_sha256") != file_hash(base / "files.json")
        or manifest.get("low_responses_sha256") != file_hash(low / "responses.jsonl")
        or manifest.get("prompt_file_sha256") != prompt_hash
        or file_hash(judge / "system_prompt.txt") != prompt_hash
    ):
        raise ValueError("recheck source, prompt or low response snapshot mismatch")
    low_protocol = _json(low / "protocol.json")
    protocol = _json(responses / "protocol.json")
    if _json(judge / "low_protocol.json") != low_protocol:
        raise ValueError("recheck low protocol snapshot mismatch")
    if (
        protocol.get("judge_sha256") != file_hash(judge / "files.json")
        or protocol.get("reasoning_effort") != "high"
        or low_protocol.get("reasoning_effort") != "low"
        or protocol.get("model") != "deepseek-v4-pro"
        or protocol.get("thinking") != {"type": "enabled"}
        or {k: v for k, v in protocol.items() if k not in {"judge_sha256", "reasoning_effort"}}
        != {k: v for k, v in low_protocol.items() if k not in {"judge_sha256", "reasoning_effort"}}
    ):
        raise ValueError("recheck response protocol mismatch")

    selected_pairs = read_jsonl(judge / "pairs.jsonl")
    selected = _unique_pairs(selected_pairs)
    selection = read_jsonl(judge / "selection.jsonl")
    reasons = {r["pair_id"]: r["reason"] for r in selection}
    if (
        not selected
        or len(reasons) != len(selection)
        or reasons.keys() != selected.keys()
        or manifest.get("pairs") != len(selected)
        or manifest.get("requested_judgments") != 2 * len(selected)
    ):
        raise ValueError("recheck selection must contain unique pairs and both orientations")
    for p, pair in selected.items():
        if (
            pairs.get(p) != pair
            or p not in rejected
            or reasons[p] != rejected[p]["reason"]
            or (
                version == "grade-high-recheck-v1"
                and any(versions.get((p, o)) != "rubric-v4" for o in ("ab", "ba"))
            )
        ):
            raise ValueError("recheck pair, split or original rejection category mismatch")
    if version == "grade-high-recheck-v2":
        from kreda.rl.judge_recheck import complete_tasks

        source_tasks = judge / "source_tasks.jsonl"
        if source_tasks.exists():
            _published(judge, {"source_tasks.jsonl"})
        tasks = complete_tasks(
            base,
            selected_pairs,
            tasks,
            source_tasks=source_tasks if source_tasks.exists() else None,
        )
    expected = {(p, o) for p in selected for o in ("ab", "ba")}
    selected_tasks = read_jsonl(judge / "tasks.jsonl")
    if (
        manifest.get("task_sha256") != digest(selected_tasks)
        or len(selected_tasks) != len(expected)
        or {(t["pair_id"], t["orientation"]) for t in selected_tasks} != expected
        or any(tasks.get((t["pair_id"], t["orientation"])) != t for t in selected_tasks)
    ):
        raise ValueError("recheck tasks differ from original evidence or pair orientations")
    snapshot = _index(read_jsonl(judge / "low_responses.jsonl"), expected)
    if snapshot != {k: rows[k] for k in expected}:
        raise ValueError("low response snapshot mismatch")
    high_rows = _index(read_jsonl(responses / "responses.jsonl"), expected)
    if high_rows.keys() != expected:
        raise ValueError("incomplete recheck: finish both judgments for every selected pair")
    response_hash = file_hash(responses / "responses.jsonl")
    provenance = [
        {
            "pair_id": p,
            "orientation": o,
            "annotation_version": "rubric-v4",
            "judge_sha256": protocol["judge_sha256"],
            "prompt_sha256": prompt_hash,
            "protocol_sha256": digest(protocol),
            "response_file_sha256": response_hash,
            "response_sha256": digest(row),
            "batch": protocol["judge_sha256"],
        }
        for (p, o), row in high_rows.items()
    ]
    return selected_pairs, high_rows, provenance, protocol


def merge_labels(judge, base_responses, rechecks, output, *, minimum_confidence=0.6):
    
    judge, low, output = (Path(p).resolve() for p in (judge, base_responses, output))
    batches = sorted({(Path(j).resolve(), Path(r).resolve()) for j, r in rechecks})
    inputs = {judge, low} | {p for batch in batches for p in batch}
    if output.exists():
        raise FileExistsError(f"refusing to overwrite labels: {output}")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in inputs):
        raise ValueError("output must be separate from judge and response directories")
    with ExitStack() as locks:
        for response_dir in sorted({low} | {r for _, r in batches}):
            locks.enter_context(_locked(response_dir))
        _published(
            judge,
            {
                "manifest.json",
                "pairs.jsonl",
                "tasks.jsonl",
                "traces.jsonl",
                "system_prompt.txt",
                "carried_responses.jsonl",
                "source_protocol.json",
            },
        )
        _, pairs, rows, provenance = _combined(judge, low)
        pair_map = _unique_pairs(pairs)
        base_accepted, base_rejected = _classify(pairs, rows, provenance, minimum_confidence)
        if any(r["reason"] == "missing" for r in base_rejected):
            raise ValueError("incomplete base judgments")
        accepted = {r["pair_id"]: {k: r[k] for k in ("pair_id", "target")} for r in base_accepted}
        rejected = {r["pair_id"]: r for r in base_rejected}
        final_rejected = dict(rejected)
        versions = {(r["pair_id"], r["orientation"]): r["annotation_version"] for r in provenance}
        tasks = {(t["pair_id"], t["orientation"]): t for t in read_jsonl(judge / "tasks.jsonl")}
        audit = list(provenance)
        label_sources = {
            r["pair_id"]: {
                "pair_id": r["pair_id"],
                "source": "base",
                "annotation_version": r["annotation_version"],
            }
            for r in base_accepted
        }
        protocols = {
            digest(proto): proto
            for proto in (_json(judge / "source_protocol.json"), _json(low / "protocol.json"))
        }
        reviewed, summaries = {}, []
        for batch_judge, responses in batches:
            selected, high_rows, high_provenance, protocol = _recheck(
                batch_judge,
                responses,
                base=judge,
                low=low,
                pairs=pair_map,
                tasks=tasks,
                rows=rows,
                rejected=rejected,
                versions=versions,
            )
            if reviewed.keys() & {p["pair_id"] for p in selected}:
                raise ValueError(
                    "overlapping recheck batches; do not select among repeated judgments"
                )
            good, bad = _classify(selected, high_rows, high_provenance, minimum_confidence)
            batch_id = protocol["judge_sha256"]
            for r in good:
                p = r["pair_id"]
                accepted[p] = {"pair_id": p, "target": r["target"]}
                del final_rejected[p]
                label_sources[p] = {
                    "pair_id": p,
                    "source": "recheck",
                    "batch": batch_id,
                    "annotation_version": "rubric-v4",
                }
            for r in bad:
                final_rejected[r["pair_id"]] = dict(
                    r, base_reason=rejected[r["pair_id"]]["reason"], batch=batch_id
                )
            for r in good + bad:
                p = r["pair_id"]
                reviewed[p] = {
                    "pair_id": p,
                    "batch": batch_id,
                    "base_reason": rejected[p]["reason"],
                    "status": r.get("reason", "accepted"),
                }
            audit.extend(high_provenance)
            protocols[digest(protocol)] = protocol
            summaries.append(
                {
                    "judge_sha256": batch_id,
                    "response_file_sha256": file_hash(responses / "responses.jsonl"),
                    "pairs": len(selected),
                    "added": len(good),
                    "rejected": len(bad),
                    "rejected_by_reason": dict(Counter(r["reason"] for r in bad)),
                }
            )
        
        result = {
            "version": "grade-merged-labels-v1",
            "dataset_name": "KREDA preference dataset",
            "judge_sha256": file_hash(judge / "files.json"),
            "minimum_confidence": minimum_confidence,
            "base_accepted": len(base_accepted),
            "added": len(accepted) - len(base_accepted),
            "accepted": len(accepted),
            "rejected": len(final_rejected),
            "accepted_by_split": dict(Counter(pair_map[p]["split"] for p in accepted)),
            "rejected_by_reason": dict(Counter(r["reason"] for r in final_rejected.values())),
            "reviewed_rejected": len(reviewed.keys() & final_rejected.keys()),
            "not_rechecked_rejected": len(final_rejected.keys() - reviewed.keys()),
            "batches": summaries,
            "annotation_protocols": protocols,
        }
        with publication(output) as path:
            write_jsonl(path / "accepted.jsonl", [accepted[p] for p in sorted(accepted)])
            write_jsonl(
                path / "rejected.jsonl", [final_rejected[p] for p in sorted(final_rejected)]
            )
            write_jsonl(
                path / "label_provenance.jsonl", [label_sources[p] for p in sorted(label_sources)]
            )
            write_jsonl(path / "response_provenance.jsonl", audit)
            write_jsonl(path / "reviewed_pairs.jsonl", [reviewed[p] for p in sorted(reviewed)])
            write_json(path / "manifest.json", result)
        return result
