

from __future__ import annotations

import json
import shutil
from pathlib import Path

from kreda.rl import judge_cards
from kreda.rl.cli import load_pools
from kreda.rl.io import (
    canonical,
    digest,
    file_hash,
    publication,
    read_jsonl,
    verify_publication,
    write_json,
)
from kreda.rl.judge_encoding import (
    ENCODING,
    FORMAT_GUIDE,
    decode_evidence,
    encode_evidence,
    semantic_evidence,
    task_content,
)
from kreda.rl.judging import compact_pair


def _summary(values):
    values = sorted(values)
    return {
        "min": values[0],
        "median": values[len(values) // 2],
        "max": values[-1],
        "mean": sum(values) / len(values),
        "total": sum(values),
    }


def optimize_judge(source, output, *, pilot_pairs=5, baseline_responses=None, encoding="packed"):
    if encoding not in {"packed", "cards"}:
        raise ValueError("encoding must be packed or cards")
    cards = encoding == "cards"
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if pilot_pairs < 1:
        raise ValueError("pilot_pairs must be positive")
    verify_publication(source)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != "grade-judge-v1":
        raise ValueError("expected original grade-judge-v1 artifact")
    traces, pairs = load_pools([source])
    if not pairs:
        raise ValueError("empty judge artifact")
    index = {t.trace_id: t for t in traces}
    source_digests, source_sizes = {}, {}
    with (source / "tasks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            task = json.loads(line)
            key = (task["pair_id"], task["orientation"])
            if key in source_digests:
                raise ValueError("duplicate original task")
            source_digests[key] = digest(task)
            source_sizes[key] = len(task_content(task))
    expected = {(p["pair_id"], o) for p in pairs for o in ("ab", "ba")}
    if set(source_digests) != expected:
        raise ValueError("original tasks do not match pairs")
    preferred = []
    baseline_hash = None
    if baseline_responses is not None:
        baseline_responses = Path(baseline_responses)
        baseline_protocol = json.loads((baseline_responses.parent / "protocol.json").read_text())
        if baseline_protocol["judge_sha256"] != file_hash(source / "files.json"):
            raise ValueError("baseline responses belong to another judge dataset")
        baseline_hash = file_hash(baseline_responses)
        for row in read_jsonl(baseline_responses):
            if (row["pair_id"], row["orientation"]) not in expected:
                raise ValueError("unknown baseline response")
            if row["pair_id"] not in preferred:
                preferred.append(row["pair_id"])
    by_length = sorted(pairs, key=lambda p: (source_sizes[(p["pair_id"], "ab")], p["pair_id"]))
    candidates = preferred[:2] + [by_length[i]["pair_id"] for i in (0, -1, len(pairs) // 2)]
    candidates += [p["pair_id"] for p in sorted(pairs, key=lambda p: digest(p["pair_id"]))]
    selected = list(dict.fromkeys(candidates))[: min(pilot_pairs, len(pairs))]
    rank = {p: i for i, p in enumerate(selected)}
    ordered = sorted(
        pairs, key=lambda p: (rank.get(p["pair_id"], len(selected)), digest(p["pair_id"]))
    )
    prompt_original = (source / "system_prompt.txt").read_text(encoding="utf-8")
    prompt = prompt_original + FORMAT_GUIDE
    if cards:
        marker = "Region definitions are shared in a registry;"
        if marker not in prompt_original:
            raise ValueError("unexpected source prompt; cannot separate rubric from format")
        prompt = prompt_original.split(marker)[0] + judge_cards.GUIDE
    sizes, prefix_sizes, task_hashes, audit = [], [], [], []
    with publication(output) as path:
        shutil.copyfile(source / "traces.jsonl", path / "traces.jsonl")
        shutil.copyfile(source / "pairs.jsonl", path / "pairs.jsonl")
        (path / "system_prompt.txt").write_text(prompt, encoding="utf-8")
        with (path / "tasks.jsonl").open("w", encoding="utf-8") as stream:
            for number, pair in enumerate(ordered, 1):
                a, b = index[pair["a"]], index[pair["b"]]
                depth = pair["prefix_length"]
                original = compact_pair(a, b, depth)
                encoder = judge_cards.encode_cards if cards else encode_evidence
                shared, ab = encoder(original, context=a.context, remaining_steps=a.horizon - depth)
                ba = {
                    "continuation_a": ab["continuation_b"],
                    "continuation_b": ab["continuation_a"],
                }
                directions = (
                    ("ab", "ba") if int(digest(pair["pair_id"])[0], 16) % 2 == 0 else ("ba", "ab")
                )
                for orientation in directions:
                    comparison = ab if orientation == "ab" else ba
                    old_evidence = original if orientation == "ab" else compact_pair(b, a, depth)
                    old_task = {
                        "pair_id": pair["pair_id"],
                        "orientation": orientation,
                        "context": a.context,
                        "remaining_steps": a.horizon - depth,
                        **old_evidence,
                    }
                    if digest(old_task) != source_digests[(pair["pair_id"], orientation)]:
                        raise ValueError("original task content differs from frozen traces")
                    if cards:
                        decoded = old_evidence
                        check_shared, check_comparison = judge_cards.encode_cards(
                            old_evidence, context=a.context, remaining_steps=a.horizon - depth
                        )
                        if (shared, comparison) != (check_shared, check_comparison):
                            raise ValueError("card orientation verification failed")
                    else:
                        decoded = decode_evidence(shared, comparison)
                        if semantic_evidence(decoded) != semantic_evidence(old_evidence):
                            raise ValueError("lossless evidence verification failed")
                    task = {
                        "pair_id": pair["pair_id"],
                        "orientation": orientation,
                        "encoding": judge_cards.ENCODING if cards else ENCODING,
                        "shared": shared,
                        "comparison": comparison,
                    }
                    content = task_content(task)
                    sizes.append(len(content))
                    prefix_sizes.append(len(content.split("\nCOMPARISON\n")[0]))
                    task_hashes.append(digest(task))
                    stream.write(canonical(task) + "\n")
                    audit.append(
                        {
                            "pair_id": pair["pair_id"],
                            "orientation": orientation,
                            "semantic_sha256": digest(semantic_evidence(decoded)),
                            "original_characters": source_sizes[(pair["pair_id"], orientation)],
                            "packed_characters": len(content),
                        }
                    )
                if number % 25 == 0 or number == len(ordered):
                    mode = "summarized" if cards else "packed"
                    print(f"verified and {mode} pairs {number}/{len(ordered)}", flush=True)
        old_total = sum(source_sizes.values())
        write_json(path / "encoding_audit.json", audit)
        write_json(
            path / "manifest.json",
            {
                "version": judge_cards.ENCODING if cards else ENCODING,
                "anchor_length": manifest["anchor_length"],
                "pairs": len(pairs),
                "requested_judgments": 2 * len(pairs),
                "split_counts": manifest["split_counts"],
                "source_judge_sha256": file_hash(source / "files.json"),
                "source_prompt_sha256": digest(prompt_original),
                "prompt_sha256": digest(prompt),
                "task_sha256": digest(task_hashes),
                "quality_prompt_preserved": not cards,
                "quality_criterion_preserved": True,
                "verified_source_pairs": len(pairs),
                "verified_lossless_pairs": 0 if cards else len(pairs),
                "numeric_rounding": cards,
                "summary_policy": judge_cards.POLICY if cards else None,
                "user_payload_characters": _summary(sizes),
                "original_user_payload_characters": _summary(list(source_sizes.values())),
                "user_character_reduction_fraction": 1 - sum(sizes) / old_total,
                "shared_prefix_characters": _summary(prefix_sizes),
                "original_total_input_characters": old_total
                + 2 * len(pairs) * len(prompt_original),
                "packed_total_input_characters": sum(sizes) + 2 * len(pairs) * len(prompt),
                "pilot_pair_ids": selected,
                "pilot_requested_judgments": 2 * len(selected),
                "baseline_responses_sha256": baseline_hash,
                "request_order": "adjacent independent AB/BA calls; first orientation hash-balanced",
                "cache_note": "shared input prefix identical; provider cache hits not guaranteed",
            },
        )
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))
