

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from kreda.rl.io import file_hash, read_jsonl, verify_publication


def _read(path):
    return read_jsonl(path) if path.exists() else []


def judge_report(judge, responses, *, baseline_responses=None):
    judge, responses = Path(judge), Path(responses)
    verify_publication(judge)
    manifest = json.loads((judge / "manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((responses / "protocol.json").read_text(encoding="utf-8"))
    if protocol["judge_sha256"] != file_hash(judge / "files.json"):
        raise ValueError("responses belong to another judge artifact")
    rows = _read(responses / "responses.jsonl")
    usage = _read(responses / "usage.jsonl")
    failures = _read(responses / "failures.jsonl")
    attempts = _read(responses / "attempts.jsonl")
    groups = defaultdict(dict)
    for row in rows:
        if row["orientation"] in groups[row["pair_id"]]:
            raise ValueError("duplicate response")
        groups[row["pair_id"]][row["orientation"]] = row
    full = {k: v for k, v in groups.items() if set(v) == {"ab", "ba"}}
    reverse = {"A": "B", "B": "A", "Tie": "Tie", "Abstain": "Abstain"}
    consistent = sum(v["ab"]["winner"] == reverse[v["ba"]["winner"]] for v in full.values())
    accepted = sum(
        v["ab"]["winner"] in {"A", "B"}
        and v["ab"]["winner"] == reverse[v["ba"]["winner"]]
        and min(v["ab"]["confidence"], v["ba"]["confidence"]) >= 0.6
        for v in full.values()
    )
    totals = Counter()
    for row in usage:
        u = row.get("usage", {})
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(u.get(field), (int, float)):
                totals[field] += u[field]
        hit = u.get(
            "prompt_cache_hit_tokens", u.get("prompt_tokens_details", {}).get("cached_tokens")
        )
        if isinstance(hit, (int, float)):
            totals["cache_hit_tokens"] += hit
        reasoning = u.get("completion_tokens_details", {}).get("reasoning_tokens")
        if isinstance(reasoning, (int, float)):
            totals["reasoning_tokens"] += reasoning
    report = {
        "model": protocol["model"],
        "generation_options": {
            k: protocol[k] for k in ("thinking", "reasoning_effort", "max_tokens") if k in protocol
        },
        "attempts": len(attempts),
        "successful_judgments": len(rows),
        "remaining_judgments": manifest["requested_judgments"] - len(rows),
        "failure_types": dict(Counter(r["error_type"] for r in failures)),
        "winner_counts": dict(Counter(r["winner"] for r in rows)),
        "complete_bidirectional_pairs": len(full),
        "consistent_bidirectional_pairs": consistent,
        "accepted_pairs_at_confidence_0_6": accepted,
        "observed_usage_totals": dict(totals),
        "mean_latency_seconds": mean(r["latency_seconds"] for r in usage) if usage else None,
        "mean_prompt_tokens": totals["prompt_tokens"] / len(usage) if usage else None,
        "mean_completion_tokens": totals["completion_tokens"] / len(usage) if usage else None,
        "cache_hit_fraction": totals["cache_hit_tokens"] / totals["prompt_tokens"]
        if totals["prompt_tokens"]
        else None,
        "note": "Pilot agreement/consistency are diagnostics, not proof of label correctness; inspect reasons against evidence.",
    }
    report["attempts_without_usage"] = len(
        {r["attempt"] for r in attempts} - {r["attempt"] for r in usage}
    )
    summary_path = responses / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        report["latest_run"] = {
            k: summary[k] for k in ("workers", "run_wall_time_seconds") if k in summary
        }
    from urllib.parse import urlsplit

    if (
        protocol["model"] == "deepseek-flash"
        and urlsplit(protocol["base_url"]).hostname == "api.deepseek.com"
    ):
        cost = (
            max(0, totals["prompt_tokens"] - totals["cache_hit_tokens"])
            + 0.02 * totals["cache_hit_tokens"]
            + 4 * totals["completion_tokens"]
        ) / 1_000_000
        report["cost_estimate"] = {
            "observed_offpeak_rmb": cost,
            "observed_peak_rmb": 2 * cost,
            "offpeak_rmb_per_accepted_pair": cost / accepted if accepted else None,
            "prices_rmb_per_million": {"input_miss": 1, "input_hit": 0.02, "output": 4},
            "source": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing",
            "checked_date": "2026-09-21",
            "note": "Scenario estimates, not a bill; only recorded usage included, reasoning is already in output. Cache and quality on new pairs may differ.",
        }
    if baseline_responses is not None:
        baseline_responses = Path(baseline_responses)
        baseline_protocol = json.loads((baseline_responses.parent / "protocol.json").read_text())
        if baseline_protocol["judge_sha256"] != manifest.get("source_judge_sha256"):
            raise ValueError("baseline judge does not match original artifact")
        for key in (
            "model",
            "base_url",
            "thinking",
            "reasoning_effort",
            "max_tokens",
            "temperature",
        ):
            if baseline_protocol.get(key) != protocol.get(key):
                raise ValueError(f"baseline generation protocol differs: {key}")
        before = {(r["pair_id"], r["orientation"]): r for r in read_jsonl(baseline_responses)}
        after = {(r["pair_id"], r["orientation"]): r for r in rows}
        matched = sorted(set(before) & set(after))
        old_usage = {
            (r["pair_id"], r["orientation"]): r
            for r in _read(baseline_responses.parent / "usage.jsonl")
        }
        new_usage = {(r["pair_id"], r["orientation"]): r for r in usage}
        comparable = [k for k in matched if k in old_usage and k in new_usage]
        comparisons = []
        for key in matched:
            comparisons.append(
                {
                    "pair_id": key[0],
                    "orientation": key[1],
                    "original_winner": before[key]["winner"],
                    "packed_winner": after[key]["winner"],
                    "original_reason": before[key]["reason"],
                    "packed_reason": after[key]["reason"],
                }
            )
        report["baseline_comparison"] = {
            "matched_judgments": len(matched),
            "same_winner": sum(before[k]["winner"] == after[k]["winner"] for k in matched),
            "matched_prompt_tokens_original": sum(
                old_usage[k]["usage"].get("prompt_tokens", 0) for k in comparable
            ),
            "matched_prompt_tokens_packed": sum(
                new_usage[k]["usage"].get("prompt_tokens", 0) for k in comparable
            ),
            "reasons": comparisons,
        }
    report["pilot_responses"] = [
        r for r in rows if r["pair_id"] in manifest.get("pilot_pair_ids", [])
    ]
    return report
