

from __future__ import annotations

import json
import math
import os
import shutil
from collections import Counter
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
from kreda.rl.judge_result import validate_result
from kreda.rl.judge_rubric import REVISION, revised_prompt

REVERSE = {"A": "B", "B": "A", "Tie": "Tie", "Abstain": "Abstain"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path):
    return read_jsonl(path) if path.exists() else []


def _index(rows, expected):
    result = {}
    for row in rows:
        key = row["pair_id"], row["orientation"]
        if key not in expected or key in result:
            raise ValueError("duplicate or unknown saved judgment")
        validate_result({k: row[k] for k in ("winner", "confidence", "reason")})
        result[key] = row
    return result


def prepare_revision(source, responses, output, *, pilot_pairs=20, seed=20260921):
    source, responses, output = Path(source), Path(responses), Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen revision: {output}")
    if any(output.resolve().is_relative_to(p.resolve()) for p in (source, responses)):
        raise ValueError("output must be separate from source and response directories")
    if pilot_pairs < 1:
        raise ValueError("pilot_pairs must be positive")
    verify_publication(source)
    hashes = _json(source / "files.json")
    required = {"tasks.jsonl", "traces.jsonl", "pairs.jsonl", "manifest.json", "system_prompt.txt"}
    if not required <= hashes.keys():
        raise ValueError("source publication is missing required hashes")
    manifest = _json(source / "manifest.json")
    if manifest.get("version") != "grade-judge-cards-v3" or manifest.get("prompt_revision"):
        raise ValueError("expected original cards-v3, not another prompt revision")
    prompt = revised_prompt((source / "system_prompt.txt").read_text(encoding="utf-8"))
    pairs = read_jsonl(source / "pairs.jsonl")
    pair_ids = {p["pair_id"] for p in pairs}
    expected = {(p, o) for p in pair_ids for o in ("ab", "ba")}
    tasks = read_jsonl(source / "tasks.jsonl")
    if (
        len(pair_ids) != len(pairs)
        or len(tasks) != len(expected)
        or {(t["pair_id"], t["orientation"]) for t in tasks} != expected
        or any(t.get("encoding") != "grade-judge-cards-v3" for t in tasks)
    ):
        raise ValueError("source tasks do not match unique pairs and both orientations")
    lock = responses / "RUNNING.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        protocol = _json(responses / "protocol.json")
        if protocol.get("judge_sha256") != file_hash(source / "files.json"):
            raise ValueError("source response protocol does not match source judge")
        saved = _index(read_jsonl(responses / "responses.jsonl"), expected)
        attempts = read_jsonl(responses / "attempts.jsonl")
        if any((r["pair_id"], r["orientation"]) not in expected for r in attempts):
            raise ValueError("unknown task in source attempt journal")
        observed = {r["pair_id"] for r in attempts} | {p for p, _ in saved}
        untouched = sorted(pair_ids - observed, key=lambda p: digest([seed, p]))
        if len(untouched) < pilot_pairs:
            raise ValueError("not enough never-attempted pairs for the requested frozen pilot")
        pilot = untouched[:pilot_pairs]
        rank = {p: n for n, p in enumerate(pilot)}
        pending = [t for t in tasks if (t["pair_id"], t["orientation"]) not in saved]
        pending.sort(
            key=lambda t: (
                0 if t["pair_id"] in rank else (2 if t["pair_id"] in observed else 1),
                rank.get(t["pair_id"], len(rank)),
                digest([seed, t["pair_id"]]),
            )
        )
        snapshot = {
            name: file_hash(responses / name)
            for name in (
                "protocol.json",
                "responses.jsonl",
                "attempts.jsonl",
                "raw_responses.jsonl",
                "usage.jsonl",
                "failures.jsonl",
                "recovery.jsonl",
                "normalizations.jsonl",
            )
            if (responses / name).exists()
        }
        result = {
            **{
                k: manifest[k]
                for k in (
                    "version",
                    "anchor_length",
                    "pairs",
                    "split_counts",
                    "summary_policy",
                    "numeric_rounding",
                )
                if k in manifest
            },
            "prompt_revision": REVISION,
            "encoding_unchanged": True,
            "pilot_requested_judgments": 2 * len(pilot),
            "source_judge_sha256": file_hash(source / "files.json"),
            "source_prompt_sha256": digest(
                (source / "system_prompt.txt").read_text(encoding="utf-8")
            ),
            "prompt_sha256": digest(prompt),
            "task_sha256": digest([digest(t) for t in pending]),
            "requested_judgments": len(pending),
            "total_requested_judgments": len(expected),
            "carried_judgments": len(saved),
            "pilot_pair_ids": pilot,
            "pilot_selection": {"seed": seed, "method": "sha256 rank among never-attempted pairs"},
            "mixed_version_policy": "exclude pair from training labels",
            "source_response_files": snapshot,
            "quality_prompt_preserved": False,
        }
        with publication(output) as path:
            for name in ("traces.jsonl", "pairs.jsonl"):
                shutil.copyfile(source / name, path / name)
            shutil.copyfile(source / "files.json", path / "source_files.json")
            shutil.copyfile(source / "system_prompt.txt", path / "source_system_prompt.txt")
            shutil.copyfile(responses / "protocol.json", path / "source_protocol.json")
            shutil.copyfile(responses / "responses.jsonl", path / "carried_responses.jsonl")
            (path / "system_prompt.txt").write_text(prompt, encoding="utf-8")
            write_jsonl(path / "tasks.jsonl", pending)
            write_json(path / "manifest.json", result)
        return result
    finally:
        lock.unlink()


def _combined(judge, responses):
    judge, responses = Path(judge), Path(responses)
    verify_publication(judge)
    manifest = _json(judge / "manifest.json")
    if manifest.get("prompt_revision") != REVISION:
        raise ValueError("expected rubric-v4 revision")
    pairs = read_jsonl(judge / "pairs.jsonl")
    expected = {(p["pair_id"], o) for p in pairs for o in ("ab", "ba")}
    old_rows = read_jsonl(judge / "carried_responses.jsonl")
    old = _index(old_rows, expected)
    tasks = read_jsonl(judge / "tasks.jsonl")
    pending = {(t["pair_id"], t["orientation"]) for t in tasks}
    if len(pending) != len(tasks) or pending != expected - old.keys():
        raise ValueError("revision does not partition source and pending tasks")
    protocol = _json(responses / "protocol.json")
    if protocol.get("judge_sha256") != file_hash(judge / "files.json"):
        raise ValueError("new response protocol does not match revised judge")
    new = _index(_rows(responses / "responses.jsonl"), pending)
    source_protocol = _json(judge / "source_protocol.json")
    if source_protocol.get("judge_sha256") != manifest["source_judge_sha256"]:
        raise ValueError("source protocol mismatch")
    provenance = []
    for version, rows, proto, response_hash, prompt_hash in (
        (
            "source",
            old,
            source_protocol,
            file_hash(judge / "carried_responses.jsonl"),
            manifest["source_prompt_sha256"],
        ),
        (
            REVISION,
            new,
            protocol,
            file_hash(responses / "responses.jsonl") if new else None,
            manifest["prompt_sha256"],
        ),
    ):
        for (p, o), row in rows.items():
            provenance.append(
                {
                    "pair_id": p,
                    "orientation": o,
                    "annotation_version": version,
                    "judge_sha256": proto["judge_sha256"],
                    "prompt_sha256": prompt_hash,
                    "protocol_sha256": digest(proto),
                    "response_file_sha256": response_hash,
                    "response_sha256": digest(row),
                }
            )
    return manifest, pairs, {**old, **new}, provenance


def _classify(pairs, rows, provenance, minimum_confidence):
    if not math.isfinite(minimum_confidence) or not 0 <= minimum_confidence <= 1:
        raise ValueError("minimum_confidence must be between 0 and 1")
    versions = {(r["pair_id"], r["orientation"]): r["annotation_version"] for r in provenance}
    accepted, rejected = [], []
    for pair in pairs:
        p = pair["pair_id"]
        if any((p, o) not in rows for o in ("ab", "ba")):
            rejected.append({"pair_id": p, "reason": "missing"})
            continue
        a, b = (rows[p, o] for o in ("ab", "ba"))
        reason = None
        if versions[p, "ab"] != versions[p, "ba"]:
            reason = "mixed_prompt_versions"
        elif a["winner"] in {"Tie", "Abstain"} or b["winner"] in {"Tie", "Abstain"}:
            reason = "abstain_or_tie"
        elif a["winner"] != REVERSE[b["winner"]]:
            reason = "inconsistent"
        elif min(a["confidence"], b["confidence"]) < minimum_confidence:
            reason = "low_confidence"
        if reason:
            rejected.append({"pair_id": p, "reason": reason})
        else:
            accepted.append(
                {
                    "pair_id": p,
                    "target": float(a["winner"] == "A"),
                    "annotation_version": versions[p, "ab"],
                }
            )
    return accepted, rejected


def revision_report(judge, responses):
    from kreda.rl.judge_report import judge_report

    manifest, pairs, rows, provenance = _combined(judge, responses)
    accepted, rejected = _classify(pairs, rows, provenance, 0.6)
    pilot_ids = set(manifest["pilot_pair_ids"])
    full_pilot = [p for p in pilot_ids if all((p, o) in rows for o in ("ab", "ba"))]
    same = [p for p in full_pilot if rows[p, "ab"]["winner"] == REVERSE[rows[p, "ba"]["winner"]]]
    accepted_ids = {r["pair_id"] for r in accepted}
    new_report = judge_report(judge, responses)
    new_report.pop("pilot_responses", None)
    return {
        "prompt_revision": REVISION,
        "new_run": new_report,
        "combined": {
            "saved_judgments": len(rows),
            "carried_judgments": manifest["carried_judgments"],
            "remaining_judgments": manifest["total_requested_judgments"] - len(rows),
            "accepted_pairs": len(accepted),
            "accepted_pairs_by_version": dict(Counter(r["annotation_version"] for r in accepted)),
            "excluded_or_pending_pairs": dict(Counter(r["reason"] for r in rejected)),
        },
        "pilot": {
            "planned_pairs": len(pilot_ids),
            "complete_bidirectional_pairs": len(full_pilot),
            "consistent_bidirectional_pairs": len(same),
            "consistency_fraction": len(same) / len(full_pilot) if full_pilot else None,
            "accepted_pairs": len(pilot_ids & accepted_ids),
            "conflicting_pair_ids": sorted(set(full_pilot) - set(same)),
            "same_displayed_winner_in_both_orders": dict(
                Counter(
                    rows[p, "ab"]["winner"]
                    for p in full_pilot
                    if rows[p, "ab"]["winner"] in {"A", "B"}
                    and rows[p, "ab"]["winner"] == rows[p, "ba"]["winner"]
                )
            ),
        },
        "note": "Versions are reported separately. Agreement is not accuracy; confidence is not calibrated. New-run costs exclude previous-version spending.",
    }


def import_revision_labels(judge, responses, output, *, minimum_confidence=0.6):
    responses = Path(responses)
    fd = os.open(responses / "RUNNING.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        manifest, pairs, rows, provenance = _combined(judge, responses)
        accepted, rejected = _classify(pairs, rows, provenance, minimum_confidence)
        if any(r["reason"] == "missing" for r in rejected):
            raise ValueError(
                "missing judgments; finish the frozen pending tasks before importing labels"
            )
        result = {
            "judge_sha256": file_hash(Path(judge) / "files.json"),
            "prompt_revision": REVISION,
            "source_judge_sha256": manifest["source_judge_sha256"],
            "accepted": len(accepted),
            "rejected": len(rejected),
            "minimum_confidence": minimum_confidence,
            "accepted_by_version": dict(Counter(r["annotation_version"] for r in accepted)),
            "rejected_by_reason": dict(Counter(r["reason"] for r in rejected)),
            "mixed_version_policy": manifest["mixed_version_policy"],
            "annotation_protocols": {
                "source": _json(Path(judge) / "source_protocol.json"),
                REVISION: _json(responses / "protocol.json"),
            },
        }
        with publication(output) as path:
            write_jsonl(path / "accepted.jsonl", accepted)
            write_jsonl(path / "rejected.jsonl", rejected)
            write_jsonl(path / "response_provenance.jsonl", provenance)
            write_json(path / "manifest.json", result)
        return result
    finally:
        (responses / "RUNNING.lock").unlink()
