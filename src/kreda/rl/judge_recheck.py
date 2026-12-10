

from __future__ import annotations

import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from kreda.rl.io import digest, file_hash, publication, read_jsonl, write_json, write_jsonl
from kreda.rl.judge_merge import _locked, _published, _recheck, _unique_pairs
from kreda.rl.judge_revision import _classify, _combined, _json


def complete_tasks(base, selected_pairs, tasks, *, source_tasks=None):
    
    result = dict(tasks)
    needed = {(p["pair_id"], o) for p in selected_pairs for o in ("ab", "ba")}
    missing = needed - result.keys()
    if not missing:
        return result
    if source_tasks is not None:
        expected_hash = _json(base / "source_files.json")["tasks.jsonl"]
        if file_hash(source_tasks) != expected_hash:
            raise ValueError("original source task hash mismatch")
        original = read_jsonl(source_tasks)
        index = {(t["pair_id"], t["orientation"]): t for t in original}
        if len(index) != len(original) or any(index.get(k) != t for k, t in tasks.items()):
            raise ValueError("original source tasks mismatch")
        if not needed <= index.keys():
            raise ValueError("original source tasks are incomplete")
        result.update({k: index[k] for k in missing})
        return result

    from kreda.rl.judge_cards import ENCODING, encode_cards
    from kreda.rl.judging import compact_pair
    from kreda.rl.schema import Trace

    pair_ids = {p for p, _ in missing}
    required_ids = {p[k] for p in selected_pairs if p["pair_id"] in pair_ids for k in ("a", "b")}
    traces = {
        row["trace_id"]: Trace.model_validate(row)
        for row in read_jsonl(base / "traces.jsonl")
        if row["trace_id"] in required_ids
    }
    if traces.keys() != required_ids:
        raise ValueError("frozen source traces missing for carried tasks")
    for pair in selected_pairs:
        p = pair["pair_id"]
        if p not in pair_ids:
            continue
        a, b = traces[pair["a"]], traces[pair["b"]]
        depth = pair["prefix_length"]
        shared, ab = encode_cards(
            compact_pair(a, b, depth), context=a.context, remaining_steps=a.horizon - depth
        )
        for orientation in ("ab", "ba"):
            comparison = (
                ab
                if orientation == "ab"
                else {
                    "continuation_a": ab["continuation_b"],
                    "continuation_b": ab["continuation_a"],
                }
            )
            task = {
                "pair_id": p,
                "orientation": orientation,
                "encoding": ENCODING,
                "shared": shared,
                "comparison": comparison,
            }
            key = p, orientation
            if key in tasks and tasks[key] != task:
                raise ValueError("restored cards differ from frozen pending task")
            result[key] = task
    return result


def prepare_recheck(judge, base_responses, excluded, output, *, source_judge=None):
    
    judge, low, output = (Path(p).resolve() for p in (judge, base_responses, output))
    batches = sorted({(Path(j).resolve(), Path(r).resolve()) for j, r in excluded})
    inputs = {judge, low} | {p for batch in batches for p in batch}
    if source_judge is not None:
        source_judge = Path(source_judge).resolve()
        inputs.add(source_judge)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen recheck: {output}")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in inputs):
        raise ValueError("output must be separate from inputs")
    with ExitStack() as locks:
        for response_dir in sorted({low} | {r for _, r in batches}):
            locks.enter_context(_locked(response_dir))
        _published(
            judge,
            {
                "pairs.jsonl",
                "tasks.jsonl",
                "traces.jsonl",
                "manifest.json",
                "system_prompt.txt",
                "source_files.json",
                "source_protocol.json",
                "carried_responses.jsonl",
            },
        )
        manifest, pairs, rows, provenance = _combined(judge, low)
        good, bad = _classify(pairs, rows, provenance, 0.6)
        if any(r["reason"] == "missing" for r in bad):
            raise ValueError("finish base judgments before preparing rechecks")
        pair_map = _unique_pairs(pairs)
        rejected = {r["pair_id"]: r for r in bad}
        versions = {(r["pair_id"], r["orientation"]): r["annotation_version"] for r in provenance}
        tasks = {(t["pair_id"], t["orientation"]): t for t in read_jsonl(judge / "tasks.jsonl")}
        reviewed = set()
        for previous, responses in batches:
            selected, _, _, _ = _recheck(
                previous,
                responses,
                base=judge,
                low=low,
                pairs=pair_map,
                tasks=tasks,
                rows=rows,
                rejected=rejected,
                versions=versions,
            )
            ids = {p["pair_id"] for p in selected}
            if reviewed & ids:
                raise ValueError("overlapping completed rechecks")
            reviewed.update(ids)
        ids = rejected.keys() - reviewed
        if not ids:
            raise ValueError("no never-rechecked rejected pairs remain")
        selected = [pair_map[p] for p in sorted(ids, key=lambda p: digest([20260922, p]))]
        original_tasks = None
        if source_judge is not None:
            _published(source_judge, {"tasks.jsonl"})
            if file_hash(source_judge / "files.json") != manifest["source_judge_sha256"]:
                raise ValueError("original source judge mismatch")
            original_tasks = source_judge / "tasks.jsonl"
        complete = complete_tasks(judge, selected, tasks, source_tasks=original_tasks)
        selected_tasks = []
        for pair in selected:
            p = pair["pair_id"]
            directions = ("ab", "ba") if int(digest(p)[0], 16) % 2 == 0 else ("ba", "ab")
            selected_tasks.extend(complete[p, o] for o in directions)
        result = {
            "version": "grade-high-recheck-v2",
            "rubric": "rubric-v4",
            "pairs": len(selected),
            "requested_judgments": len(selected_tasks),
            "base_accepted": len(good),
            "base_rejected": len(bad),
            "excluded_previously_reviewed": len(reviewed),
            "source_judge_sha256": file_hash(judge / "files.json"),
            "low_responses_sha256": file_hash(low / "responses.jsonl"),
            "prompt_file_sha256": file_hash(judge / "system_prompt.txt"),
            "task_sha256": digest(selected_tasks),
            "selection_counts": dict(Counter(rejected[p]["reason"] for p in ids)),
            "split_counts": dict(Counter(p["split"] for p in selected)),
            "restored_directions": sum(
                (t["pair_id"], t["orientation"]) not in tasks for t in selected_tasks
            ),
            "restoration": "original source cards" if original_tasks else "frozen trace evidence",
            "excluded_batches": [file_hash(j / "files.json") for j, _ in batches],
            "policy": "One independent high AB/BA recheck per original rejection; retain original splits.",
        }
        with publication(output) as path:
            shutil.copyfile(judge / "system_prompt.txt", path / "system_prompt.txt")
            shutil.copyfile(low / "protocol.json", path / "low_protocol.json")
            if original_tasks is not None:
                shutil.copyfile(original_tasks, path / "source_tasks.jsonl")
            write_jsonl(path / "pairs.jsonl", selected)
            write_jsonl(path / "tasks.jsonl", selected_tasks)
            write_jsonl(path / "selection.jsonl", [rejected[p["pair_id"]] for p in selected])
            write_jsonl(
                path / "low_responses.jsonl",
                [rows[p["pair_id"], o] for p in selected for o in ("ab", "ba")],
            )
            write_jsonl(
                path / "previous_provenance.jsonl", [r for r in provenance if r["pair_id"] in ids]
            )
            write_json(path / "manifest.json", result)
        return result
