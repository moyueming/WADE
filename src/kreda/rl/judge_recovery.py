

from __future__ import annotations

import json
import os
from pathlib import Path

from kreda.rl.io import digest, file_hash, read_jsonl, verify_publication, write_json
from kreda.rl.judge_encoding import task_content
from kreda.rl.judge_result import normalize_labels, validate_result
from kreda.rl.judge_runner import _append


def _normalize(content):
    if not isinstance(content, str):
        raise TypeError("content is not a string")
    changes = []
    text = content.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        changes.append("removed enclosing code fence")

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key; manual review required")
            result[key] = value
        return result

    result = json.loads(text, object_pairs_hook=object_pairs)
    result, label_changes = normalize_labels(result)
    changes.extend(label_changes)
    if not isinstance(result, dict) or set(result) != {"winner", "confidence", "reason"}:
        raise ValueError("missing or extra fields; manual review required")
    winner = result["winner"]
    if isinstance(winner, str):
        normalized = {"a": "A", "b": "B", "tie": "Tie", "abstain": "Abstain"}.get(
            winner.strip().lower()
        )
        if normalized is not None and normalized != winner:
            result["winner"] = normalized
            changes.append("normalized winner whitespace/case only")
    confidence = result["confidence"]
    if isinstance(confidence, str):
        try:
            number = json.loads(confidence.strip())
        except (ValueError, TypeError):
            raise ValueError(
                "confidence string is not a JSON number; manual review required"
            ) from None
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise TypeError("confidence string is not a JSON number; manual review required")
        result["confidence"] = number
        changes.append("converted numeric confidence string without rescaling")
    return validate_result(result), changes


def recover_responses(judge, responses, *, apply=False):
    judge, responses = Path(judge), Path(responses)
    verify_publication(judge)
    protocol = json.loads((responses / "protocol.json").read_text(encoding="utf-8"))
    if protocol["judge_sha256"] != file_hash(judge / "files.json"):
        raise ValueError("responses belong to another judge artifact")
    lock = responses / "RUNNING.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        tasks = {(r["pair_id"], r["orientation"]): r for r in read_jsonl(judge / "tasks.jsonl")}
        prompt = (judge / "system_prompt.txt").read_text(encoding="utf-8")
        attempts = {r["attempt"]: r for r in read_jsonl(responses / "attempts.jsonl")}
        raw_rows = read_jsonl(responses / "raw_responses.jsonl")
        saved = (
            read_jsonl(responses / "responses.jsonl")
            if (responses / "responses.jsonl").exists()
            else []
        )
        done = {(r["pair_id"], r["orientation"]) for r in saved}
        if len(done) != len(saved) or not done <= tasks.keys():
            raise ValueError("duplicate or unknown saved responses")
        selected = {}
        for row in raw_rows:
            key = (row["pair_id"], row["orientation"])
            attempt = attempts.get(row["attempt"])
            if (
                key not in tasks
                or attempt is None
                or any(
                    row.get(k) != attempt.get(k)
                    for k in ("pair_id", "orientation", "request_sha256")
                )
            ):
                raise ValueError("raw response journal provenance mismatch")
            payload = {k: v for k, v in protocol.items() if k not in {"judge_sha256", "base_url"}}
            payload.update(
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": task_content(tasks[key])},
                ],
            )
            if digest(payload) != row["request_sha256"]:
                raise ValueError("request hash does not match frozen task and protocol")
            if key not in selected or row["attempt"] > selected[key]["attempt"]:
                selected[key] = row
        report = {
            "offline": True,
            "applied": apply,
            "recoverable": 0,
            "recovered": 0,
            "unresolved": 0,
            "already_saved": len(done),
            "items": [],
        }
        for key, row in selected.items():
            if key in done:
                continue
            item = {"attempt": row["attempt"], "pair_id": key[0], "orientation": key[1]}
            try:
                raw = json.loads(row["body"])
                choice = raw["choices"][0]
                item["finish_reason"] = choice.get("finish_reason")
                item["content"] = choice["message"].get("content")
                if choice.get("finish_reason") != "stop":
                    raise ValueError("response did not finish with stop; cannot recover")
                result, changes = _normalize(item["content"])
                item.update(status="recoverable", normalized=result, transformations=changes)
                report["recoverable"] += 1
                if apply:
                    _append(
                        responses / "recovery.jsonl",
                        {
                            **item,
                            "request_sha256": row["request_sha256"],
                            "raw_record_sha256": digest(row),
                            "policy": "format-only-v3",
                        },
                    )
                    _append(
                        responses / "responses.jsonl",
                        {"pair_id": key[0], "orientation": key[1], **result},
                    )
                    done.add(key)
                    report["recovered"] += 1
                    item["status"] = "recovered"
            except (ValueError, KeyError, TypeError, IndexError) as error:
                item.update(status="unresolved", error=str(error))
                report["unresolved"] += 1
            report["items"].append(item)
        if apply:
            path = responses / "summary.json"
            summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            summary.update(
                attempts=len(attempts),
                completed=len(done),
                missing=len(tasks) - len(done),
                model=protocol["model"],
            )
            write_json(path, summary)
        return report
    finally:
        lock.unlink()
