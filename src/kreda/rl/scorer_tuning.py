

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from kreda.rl.collection import validate_corpus
from kreda.rl.io import digest, file_hash, read_jsonl, verify_publication, write_json, write_jsonl
from kreda.rl.judge_merge import _locked
from kreda.rl.learning import FrozenEvidenceModel
from kreda.rl.scorer_workers import cpu_budget, fit_jobs


def configurations():
    settings = [
        ("baseline32", 32, "full", 0.001, 1e-5),
        ("small16", 16, "full", 0.001, 1e-5),
        ("small8", 8, "full", 0.001, 1e-5),
        ("regularized16", 16, "full", 0.001, 0.001),
        ("slow_regularized16", 16, "full", 0.0003, 0.001),
        ("strong_regularized16", 16, "full", 0.001, 0.01),
        ("behavior32", 32, "behavior", 0.001, 1e-5),
        ("no_history32", 32, "no_history", 0.001, 1e-5),
    ]
    return [
        dict(zip(("name", "hidden_dim", "feature_mode", "learning_rate", "weight_decay"), s))
        for s in settings
    ]


def _load(pool, labels):
    from kreda.rl.cli import load_pools

    pool, labels = Path(pool), Path(labels)
    verify_publication(pool)
    verify_publication(labels)
    manifest = json.loads((labels / "manifest.json").read_text(encoding="utf-8"))
    if manifest["judge_sha256"] != file_hash(pool / "files.json"):
        raise ValueError("labels belong to another session pool")
    traces, pairs = load_pools([pool])
    return traces, pairs, read_jsonl(labels / "accepted.jsonl")


def audit_corpus(traces, pairs, labels):
    validate_corpus(traces, pairs)
    if {t.split for t in traces} - {"train", "validation", "test"}:
        raise ValueError("unexpected split")
    labels_by_id = {r["pair_id"]: r["target"] for r in labels}
    if len(labels_by_id) != len(labels) or any(
        isinstance(y, bool) or y not in (0.0, 1.0) for y in labels_by_id.values()
    ):
        raise ValueError("unique binary labels required")
    if set(labels_by_id) - {p["pair_id"] for p in pairs}:
        raise ValueError("unknown pair labels")
    fingerprints = {}
    for t in traces:
        fingerprint = digest(
            {
                "dataset": t.dataset_id,
                "context": t.context,
                "root": t.root.model_dump(mode="json"),
                "steps": [s.model_dump(mode="json") for s in t.steps],
            }
        )
        previous = fingerprints.setdefault(fingerprint, t.split)
        if previous != t.split:
            raise ValueError("identical executed session crosses splits under different IDs")
    accepted = [p for p in pairs if p["pair_id"] in labels_by_id]
    unordered = {}
    for p in accepted:
        key = tuple(sorted((p["a"], p["b"])))
        target = labels_by_id[p["pair_id"]]
        normalized = target if p["a"] == key[0] else 1 - target
        if key in unordered and unordered[key] != normalized:
            raise ValueError("contradictory labels for the same unordered session pair")
        unordered[key] = normalized
    development = {s: [p for p in accepted if p["split"] == s] for s in ("train", "validation")}
    if any(not rows for rows in development.values()):
        raise ValueError("training and validation labels are required")
    counts = {
        s: {
            "A": sum(labels_by_id[p["pair_id"]] == 1 for p in group),
            "B": sum(labels_by_id[p["pair_id"]] == 0 for p in group),
        }
        for s, group in development.items()
    }
    majority = float(counts["train"]["A"] >= counts["train"]["B"])
    validation = development["validation"]
    constant_accuracy = mean(labels_by_id[p["pair_id"]] == majority for p in validation)
    by_id = {t.trace_id: t for t in traces}
    correct, ties = 0.0, 0
    for p in validation:
        a = sum(s.outcome == "valid" for s in by_id[p["a"]].steps)
        b = sum(s.outcome == "valid" for s in by_id[p["b"]].steps)
        if a == b:
            ties += 1
            correct += 0.5
        else:
            correct += float(float(a > b) == labels_by_id[p["pair_id"]])
    return {
        "structural_checks_passed": True,
        "checks": [
            "unique trace/pair IDs",
            "lineage and shared-prefix split isolation",
            "identical executed sessions across splits",
            "contradictory unordered pair labels",
        ],
        "accepted_pairs_by_split": dict(Counter(p["split"] for p in accepted)),
        "unique_sessions_by_split": dict(Counter(t.split for t in traces)),
        "lineages_by_split": {
            s: len({t.lineage_id for t in traces if t.split == s})
            for s in ("train", "validation", "test")
        },
        "label_counts": counts,
        "baselines": {
            "train_majority": {
                "predict": "A" if majority else "B",
                "validation_accuracy": constant_accuracy,
            },
            "effective_actions": {
                "validation_accuracy": correct / len(validation),
                "ties": ties,
                "tie_policy": "0.5 credit (expected random tie break)",
            },
        },
        "note": "Test labels are not summarized or scored. Structural checks do not prove absence of every form of leakage.",
    }


def audit_dataset(pool, labels):
    return audit_corpus(*_load(pool, labels))


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    write_json(temp, value)
    temp.replace(path)


def _report(output, plan):
    groups, completed = [], 0
    for config in plan["configs"]:
        runs = []
        for seed in plan["seeds"]:
            path = output / "runs" / config["name"] / f"seed{seed}"
            if not (path / "files.json").exists() or (path / "INCOMPLETE").exists():
                continue
            verify_publication(path)
            metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            runs.append(
                {
                    "seed": seed,
                    "train": metrics["splits"]["train"],
                    "validation": metrics["splits"]["validation"],
                }
            )
        completed += len(runs)
        if len(runs) != len(plan["seeds"]):
            continue
        losses = [r["validation"]["loss"] for r in runs]
        accuracies = [r["validation"]["accuracy"] for r in runs]
        groups.append(
            {
                **config,
                "validation_loss_mean": mean(losses),
                "validation_accuracy_mean": mean(accuracies),
                "validation_accuracy_std": stdev(accuracies) if len(runs) > 1 else 0,
                "train_accuracy_mean": mean(r["train"]["accuracy"] for r in runs),
                "runs": runs,
            }
        )
    groups.sort(key=lambda r: (r["validation_loss_mean"], r["name"]))
    complete = completed == len(plan["configs"]) * len(plan["seeds"])
    
    
    full = [r for r in groups if r["feature_mode"] == "full"]
    selected = f"runs/{full[0]['name']}/seed{plan['seeds'][0]}" if complete and full else None
    return {
        "completed_runs": completed,
        "planned_runs": len(plan["configs"]) * len(plan["seeds"]),
        "ranking": groups,
        "selected_model": selected,
        "test_used_for_selection": False,
        "selection_rule": "Full-feature config with lowest mean validation BCE; deployment seed fixed in advance to first seed, not best seed.",
        "note": "Seed standard deviation measures training variability, not sampling uncertainty.",
    }


def sweep_report(output):
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    return _report(output, plan)


def run_sweep(
    pool, labels, output, *, configs=None, seeds=None, epochs=100, jobs=1, threads_per_job=1
):
    if jobs < 1 or threads_per_job < 1:
        raise ValueError("jobs and threads_per_job must be positive")
    available = cpu_budget()
    if jobs * threads_per_job > available:
        raise ValueError(
            f"requested {jobs * threads_per_job} CPU threads exceeds visible CPU budget "
            f"{available:g}; check container allocation or reduce --jobs/--threads-per-job"
        )
    pool, labels, output = (Path(p).resolve() for p in (pool, labels, output))
    configs = configurations() if configs is None else configs
    seeds = [0, 1, 2] if seeds is None else seeds
    if not configs or not seeds or len(set(seeds)) != len(seeds) or epochs < 1:
        raise ValueError("nonempty configs, unique seeds and positive epochs required")
    names = [c["name"] for c in configs]
    if len(set(names)) != len(names) or any(
        not n or not all(x.isalnum() or x == "_" for x in n) for n in names
    ):
        raise ValueError("unique simple config names required")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (pool, labels)):
        raise ValueError("sweep output must be separate from frozen inputs")
    plan = {
        "version": "grade-scorer-sweep-v1",
        "pool_sha256": file_hash(pool / "files.json"),
        "labels_sha256": file_hash(labels / "files.json"),
        "configs": configs,
        "seeds": seeds,
        "epochs": epochs,
        "batch_size": 32,
        "patience": 15,
        "evaluate_test": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    with _locked(output):
        plan_path = output / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError("sweep plan changed; use a new output directory")
        elif any(p.name != "RUNNING.lock" for p in output.iterdir()):
            raise ValueError("output is not an empty sweep directory")
        traces, pairs, accepted = _load(pool, labels)
        audit = audit_corpus(traces, pairs, accepted)
        _atomic_json(plan_path, plan)
        _atomic_json(output / "audit.json", audit)
        development_pairs = [p for p in pairs if p["split"] in {"train", "validation"}]
        development_ids = {p["pair_id"] for p in development_pairs}
        development_labels = [r for r in accepted if r["pair_id"] in development_ids]
        development_traces = [t for t in traces if t.split in {"train", "validation"}]
        total = len(configs) * len(seeds)
        pending = []
        for i, (config, seed) in enumerate(((c, s) for c in configs for s in seeds), 1):
            path = output / "runs" / config["name"] / f"seed{seed}"
            print(f"run={i}/{total} config={config['name']} seed={seed}", flush=True)
            if path.exists():
                verify_publication(path)
                metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
                if (
                    metadata.get("test_evaluated") is not False
                    or metadata["seed"] != seed
                    or metadata["feature_mode"] != config["feature_mode"]
                    or metadata["hidden_dim"] != config["hidden_dim"]
                    or metadata["requested_epochs"] != epochs
                    or metadata["labels_sha256"] != digest(development_labels)
                    or metadata["pairs_sha256"] != digest(development_pairs)
                    or metadata["optimizer"]["learning_rate"] != config["learning_rate"]
                    or metadata["optimizer"]["weight_decay"] != config["weight_decay"]
                ):
                    raise ValueError("existing run does not match frozen sweep plan")
                print("reusing completed run", flush=True)
            else:
                pending.append(
                    (config, seed, path, output / "logs" / f"{config['name']}-seed{seed}.log")
                )
        execution = {
            "jobs": jobs,
            "threads_per_job": threads_per_job,
            "cpu_budget": available,
            "pid": os.getpid(),
            "started": time.time(),
            "pending_runs": len(pending),
            "status": "running",
        }
        _atomic_json(output / "execution.json", execution)
        _atomic_json(output / "report.json", _report(output, plan))

        def completed(path):
            current = _report(output, plan)
            _atomic_json(output / "report.json", current)
            print(f"completed={current['completed_runs']}/{total} {path}", flush=True)

        try:
            fit_jobs(
                pending,
                data=(development_traces, development_pairs, development_labels, epochs),
                jobs=jobs,
                threads=threads_per_job,
                completed=completed,
            )
            execution["status"] = "completed"
        except BaseException as exc:
            execution.update(status="failed", error=str(exc))
            raise
        finally:
            execution["finished"] = time.time()
            _atomic_json(output / "execution.json", execution)
            _atomic_json(output / "report.json", _report(output, plan))
        report = _report(output, plan)
        selected = FrozenEvidenceModel.load(output / report["selected_model"])
        index = {t.trace_id: t for t in development_traces}
        targets = {r["pair_id"]: r["target"] for r in development_labels}
        scores = {}
        errors = []
        for pair in development_pairs:
            if pair["split"] != "validation" or pair["pair_id"] not in targets:
                continue
            for key in ("a", "b"):
                tid = pair[key]
                if tid not in scores:
                    t = index[tid]
                    scores[tid] = selected.score(t.steps, t.root, t.context)
            margin = scores[pair["a"]] - scores[pair["b"]]
            if float(margin > 0) != targets[pair["pair_id"]]:
                errors.append(
                    {
                        "pair_id": pair["pair_id"],
                        "a": pair["a"],
                        "b": pair["b"],
                        "target": targets[pair["pair_id"]],
                        "score_margin": margin,
                        "prefix_length": pair["prefix_length"],
                        "split": "validation",
                    }
                )
        write_jsonl(
            output / "validation_errors.jsonl",
            sorted(errors, key=lambda r: -abs(r["score_margin"])),
        )
        print(f"Completed scorer sweep: {output}", flush=True)
        return report
