

from __future__ import annotations

import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import torch

from kreda.rl.io import digest, file_hash, publication, verify_publication, write_json, write_jsonl
from kreda.rl.learning import REWARD_ACCURACY_POLICY, FrozenEvidenceModel, _metrics, _score
from kreda.rl.scorer_tuning import _load, audit_corpus, sweep_report
from kreda.rl.scorer_workers import cpu_budget

_DATA = None


def pair_summary(rows):
    if not rows:
        return {"count": 0}
    return {
        "count": len(rows),
        "accuracy": mean(
            0.5 if r["margin"] == 0 else float((r["margin"] > 0) == (r["target"] > 0.5))
            for r in rows
        ),
        "score_ties": sum(r["margin"] == 0 for r in rows),
    }


def _initialize(traces, pairs, labels, threads):
    global _DATA
    if any(t.split not in {"train", "validation"} for t in traces):
        raise ValueError("review workers accept only development traces")
    if any(p["split"] not in {"train", "validation"} for p in pairs):
        raise ValueError("review workers accept only development pairs")
    torch.set_num_threads(threads)
    if multiprocessing.current_process().name != "MainProcess":
        torch.set_num_interop_threads(1)
    _DATA = {t.trace_id: t for t in traces}, pairs, {r["pair_id"]: r["target"] for r in labels}


def _review_one(job):
    path, relative, config, seed, expected_hash = job
    frozen = FrozenEvidenceModel.load(path)
    if frozen.artifact_hash != expected_hash:
        raise ValueError("source model changed during review")
    index, pairs, targets = _DATA
    accepted = [p for p in pairs if p["pair_id"] in targets]
    ids = {p[k] for p in accepted for k in ("a", "b")}
    encoded = {
        k: torch.from_numpy(frozen.encoder.encode(index[k].steps, index[k].root, index[k].context))
        for k in sorted(ids)
    }
    splits, predictions = {}, []
    for split in ("train", "validation"):
        selected = [p for p in accepted if p["split"] == split]
        rows = [(encoded[p["a"]], encoded[p["b"]], targets[p["pair_id"]]) for p in selected]
        splits[split] = _metrics(frozen.model, rows, "reward")
        if split != "validation":
            continue
        with torch.inference_mode():
            for start in range(0, len(rows), 128):
                batch = rows[start : start + 128]
                margins = (
                    _score(frozen.model, [r[0] for r in batch])
                    - _score(frozen.model, [r[1] for r in batch])
                ).tolist()
                for p, margin in zip(selected[start : start + 128], margins):
                    a, b = index[p["a"]], index[p["b"]]
                    predictions.append(
                        {
                            "model": relative,
                            "pair_id": p["pair_id"],
                            "a": p["a"],
                            "b": p["b"],
                            "split": split,
                            "lineage_id": a.lineage_id,
                            "prefix_length": p["prefix_length"],
                            "target": targets[p["pair_id"]],
                            "margin": margin,
                            "equal_valid_actions": sum(s.outcome == "valid" for s in a.steps)
                            == sum(s.outcome == "valid" for s in b.steps),
                        }
                    )
    original = json.loads((path / "metrics.json").read_text(encoding="utf-8"))["splits"]
    matches = all(
        math.isclose(splits[s]["loss"], original[s]["loss"], rel_tol=1e-4, abs_tol=1e-5)
        and splits[s]["count"] == original[s]["count"]
        for s in splits
    )
    if not matches:
        raise ValueError(f"recomputed BCE/count differs from original: {relative}")
    strata = {
        "prefix_length": {
            str(depth): pair_summary([r for r in predictions if r["prefix_length"] == depth])
            for depth in sorted({r["prefix_length"] for r in predictions})
        },
        "valid_actions": {
            name: pair_summary([r for r in predictions if r["equal_valid_actions"] == equal])
            for name, equal in (("equal", True), ("unequal", False))
        },
    }
    return {
        "model": relative,
        "config": config["name"],
        "feature_mode": config["feature_mode"],
        "seed": seed,
        "artifact_sha256": expected_hash,
        "original_accuracy_policy": frozen.metadata.get("accuracy_policy", "legacy-unversioned"),
        "original_splits": {s: original[s] for s in splits},
        "splits": splits,
        "source_bce_matches": matches,
        "validation_strata": strata,
    }, predictions


def _check_model(path, config, seed, plan, variants):
    verify_publication(path)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    expected = {"kind": "reward", "seed": seed, "feature_mode": config["feature_mode"]}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"model configuration mismatch: {path}")
    if meta.get("test_evaluated", False) is not False:
        raise ValueError("sweep model unexpectedly evaluated test")
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    if set(metrics["splits"]) != {"train", "validation"}:
        raise ValueError("sweep metrics must contain only train/validation")
    matched = [
        name
        for name, expected_hashes in variants.items()
        if all(meta.get(k) == v for k, v in expected_hashes.items())
    ]
    if not matched:
        raise ValueError(f"model data provenance mismatch: {path}")
    optional = {"hidden_dim": config["hidden_dim"], "requested_epochs": plan["epochs"]}
    if any(k in meta and meta[k] != v for k, v in optional.items()):
        raise ValueError("model training configuration mismatch")
    optimizer = {
        "learning_rate": config["learning_rate"],
        "weight_decay": config["weight_decay"],
        "batch_size": plan["batch_size"],
        "patience": plan["patience"],
    }
    if "optimizer" in meta and any(meta["optimizer"].get(k) != v for k, v in optimizer.items()):
        raise ValueError("model optimizer mismatch")
    frozen = FrozenEvidenceModel.load(path)
    if (
        frozen.model.hidden_dim != config["hidden_dim"]
        or frozen.encoder.mode != config["feature_mode"]
    ):
        raise ValueError("model dimensions/encoder mismatch")
    return matched[0], [k for k in (*optional, "optimizer", "test_evaluated") if k not in meta]


def review_sweep(pool, labels, sweep, output, *, jobs=1, threads_per_job=1, potentials=()):
    if jobs < 1 or threads_per_job < 1:
        raise ValueError("jobs and threads must be positive")
    budget = cpu_budget()
    if jobs * threads_per_job > budget:
        raise ValueError(f"requested CPU threads exceed visible CPU budget {budget:g}")
    pool, labels, sweep, output = [Path(p).resolve() for p in (pool, labels, sweep, output)]
    potentials = [Path(p).resolve() for p in potentials]
    if any(
        output.is_relative_to(p) or p.is_relative_to(output)
        for p in (pool, labels, sweep, *potentials)
    ):
        raise ValueError("review output must be separate from all source artifacts")
    if output.exists():
        raise FileExistsError(f"review output already exists: {output}")
    plan = json.loads((sweep / "plan.json").read_text(encoding="utf-8"))
    if plan.get("version") != "grade-scorer-sweep-v1" or plan.get("evaluate_test") is not False:
        raise ValueError("expected validation-only grade-scorer-sweep-v1 plan")
    for key, folder in (("pool_sha256", pool), ("labels_sha256", labels)):
        if plan[key] != file_hash(folder / "files.json"):
            raise ValueError(f"sweep {key} does not match input publication")
    original = sweep_report(sweep)
    if original["completed_runs"] != original["planned_runs"] or not original["selected_model"]:
        raise ValueError("review requires a completed sweep with full-evidence selection")
    saved = json.loads((sweep / "report.json").read_text(encoding="utf-8"))
    if saved["selected_model"] != original["selected_model"]:
        raise ValueError("saved selection does not match original published metrics")
    traces, pairs, accepted = _load(pool, labels)
    audit = audit_corpus(traces, pairs, accepted)
    dev_traces = [t for t in traces if t.split in {"train", "validation"}]
    dev_pairs = [p for p in pairs if p["split"] in {"train", "validation"}]
    dev_ids = {p["pair_id"] for p in dev_pairs}
    dev_labels = [r for r in accepted if r["pair_id"] in dev_ids]
    
    variants = {
        name: {
            "corpus_sha256": digest([t.model_dump(mode="json") for t in ts]),
            "pairs_sha256": digest(ps),
            "labels_sha256": digest(ls),
        }
        for name, ts, ps, ls in (
            ("full-corpus", traces, pairs, accepted),
            ("development-only", dev_traces, dev_pairs, dev_labels),
        )
    }
    pending, provenance, source_files = [], {}, {}
    for name in ("plan.json", "report.json"):
        source_files[str(sweep / name)] = file_hash(sweep / name)
    for config in plan["configs"]:
        for seed in plan["seeds"]:
            relative = f"runs/{config['name']}/seed{seed}"
            path = (sweep / relative).resolve()
            if not path.is_relative_to(sweep):
                raise ValueError("model path escapes sweep")
            matched, missing = _check_model(path, config, seed, plan, variants)
            sha = file_hash(path / "files.json")
            source_files[str(path / "files.json")] = sha
            provenance[relative] = {"metadata_scope": matched, "legacy_missing_fields": missing}
            pending.append((path, relative, config, seed, sha))
    potential_info = []
    for path in potentials:
        frozen = FrozenEvidenceModel.load(path)
        if frozen.kind != "potential":
            raise ValueError("expected potential artifact")
        matches = [job[1] for job in pending if job[4] == frozen.metadata.get("reward_sha256")]
        potential_info.append(
            {
                "path": str(path),
                "artifact_sha256": frozen.artifact_hash,
                "reward_sha256": frozen.metadata.get("reward_sha256"),
                "matching_sweep_models": matches,
                "matches_selected_reward": original["selected_model"] in matches,
            }
        )
        source_files[str(path / "files.json")] = frozen.artifact_hash
    keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    previous = {k: os.environ.get(k) for k in keys}
    old_threads = torch.get_num_threads()
    os.environ.update({k: str(threads_per_job) for k in keys})
    try:
        with publication(output):
            if jobs == 1:
                _initialize(dev_traces, dev_pairs, dev_labels, threads_per_job)
                results = [_review_one(job) for job in pending]
            else:
                with ProcessPoolExecutor(
                    max_workers=min(jobs, len(pending)),
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize,
                    initargs=(dev_traces, dev_pairs, dev_labels, threads_per_job),
                ) as executor:
                    results = list(executor.map(_review_one, pending))
            runs = [r for r, _ in results]
            ranking = []
            for config in plan["configs"]:
                group = [r for r in runs if r["config"] == config["name"]]
                accuracies = [r["splits"]["validation"]["accuracy"] for r in group]
                ranking.append(
                    {
                        "name": config["name"],
                        "feature_mode": config["feature_mode"],
                        "validation_loss_mean": mean(
                            r["splits"]["validation"]["loss"] for r in group
                        ),
                        "validation_accuracy_mean": mean(accuracies),
                        "validation_accuracy_std": stdev(accuracies) if len(group) > 1 else 0,
                        "train_accuracy_mean": mean(
                            r["splits"]["train"]["accuracy"] for r in group
                        ),
                        "validation_score_ties": [
                            r["splits"]["validation"]["score_ties"] for r in group
                        ],
                    }
                )
            for path, sha in source_files.items():
                if file_hash(path) != sha:
                    raise ValueError("source changed during review")
            for path, *_ in pending:
                verify_publication(path)
            for path in potentials:
                verify_publication(path)
            report = {
                "version": "grade-frozen-scorer-review-v1",
                "accuracy_policy": REWARD_ACCURACY_POLICY,
                "source_sweep": str(sweep),
                "source_files_sha256": source_files,
                "pool_sha256": plan["pool_sha256"],
                "labels_sha256": plan["labels_sha256"],
                "selected_model": original["selected_model"],
                "selection_changed": False,
                "reviewed_runs": len(runs),
                "test_scored": False,
                "jobs": jobs,
                "threads_per_job": threads_per_job,
                "cpu_budget": budget,
                "ranking": sorted(ranking, key=lambda r: r["validation_loss_mean"]),
                "runs": runs,
                "provenance": provenance,
                "potentials": potential_info,
            }
            write_json(output / "report.json", report)
            write_json(output / "audit.json", audit)
            write_jsonl(
                output / "validation_predictions.jsonl", [p for _, ps in results for p in ps]
            )
    finally:
        torch.set_num_threads(old_threads)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return report
