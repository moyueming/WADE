

from __future__ import annotations

import math


def validate_result(result):
    if not isinstance(result, dict) or set(result) != {"winner", "confidence", "reason"}:
        raise ValueError("judge JSON must contain exactly winner, confidence, reason")
    if not isinstance(result["winner"], str) or result["winner"] not in {
        "A",
        "B",
        "Tie",
        "Abstain",
    }:
        raise ValueError("winner must be A, B, Tie or Abstain")
    confidence = result["confidence"]
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be a finite JSON number between 0 and 1")
    if not isinstance(result["reason"], str) or not result["reason"].strip():
        raise ValueError("reason must be a nonempty JSON string")
    return result


def normalize_labels(result):
    
    if not isinstance(result, dict):
        return result, []
    normalized = dict(result)
    changes = []
    if (
        set(normalized) == {"winner", "confidence", "reason", "type"}
        and normalized["type"] == "json_object"
    ):
        del normalized["type"]
        changes.append("removed redundant type=json_object format marker")
    if (
        set(normalized) == {"winner", "confidence", "reason", "note"}
        and isinstance(normalized["reason"], str)
        and normalized["reason"].strip()
        and isinstance(normalized["note"], str)
        and normalized["note"].strip()
    ):
        normalized["reason"] += "\n\nNote: " + normalized.pop("note")
        changes.append("appended string note verbatim to reason")
    winner = normalized.get("winner")
    if isinstance(winner, str):
        alias = {"Continuation A": "A", "Continuation B": "B"}.get(winner)
        if alias is not None:
            normalized["winner"] = alias
            changes.append(f"mapped explicit label {winner!r} to {alias!r}")
    return normalized, changes
