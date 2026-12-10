
from __future__ import annotations

import csv
import json
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from kreda.rl.io import file_hash, write_json
from kreda.rl.pipeline_artifacts import validate
from kreda.rl.pipeline_plan import LABELS, METHODS, model_id

DONE = "TRAIN_DEV_ALL_DONE"


def summarize(tasks, states):
    models, runs, sessions = 0, 0, 0
    methods = {method: {"label": LABELS[method], "models": 0, "development_runs": 0,
                        "development_sessions": 0} for method in METHODS}
    failures = []
    all_verified = len(tasks) == 55 and len(states) == 55
    for task in tasks:
        state = states.get(task["id"], {})
        receipt = state.get("receipt")
        if state.get("state") != "completed" or not receipt:
            all_verified = False
            if state.get("state") in {"failed", "blocked"}:
                failures.append({"task": task["id"], "state": state["state"],
                                 "error": state.get("error"), "attempts": state.get("attempts", [])})
            continue
        row = methods[task["method"]]
        if task["kind"] == "development":
            count = receipt.get("sessions", 0)
            if count != task["episodes"]:
                all_verified = False
            runs += 1
            sessions += count
            row["development_runs"] += 1
            row["development_sessions"] += count
        else:
            models += 1
            row["models"] += 1
    complete = all_verified and (models, runs, sessions) == (25, 30, 600)
    return {"status": DONE if complete else "TRAIN_DEV_INCOMPLETE",
            "scope": "Galaxy five-seed training and 20-session development evaluation only",
            "models_verified": models, "development_runs_verified": runs,
            "development_sessions_verified": sessions, "expected_models": 25,
            "expected_development_runs": 30, "expected_development_sessions": 600,
            "task_states": dict(Counter(s.get("state", "unknown") for s in states.values())),
            "methods": methods, "failures": failures, "api_calls": 0,
            "formal_quality_evaluation_completed": False,
            "generated_at": datetime.now(UTC).isoformat()}


def write_report(output, *, revalidate=True):
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text())
    tasks = plan["tasks"]
    states = json.loads((output / "status.json").read_text())
    errors, resolved = [], {}
    if revalidate:
        pending = list(tasks)
        while pending:
            progress = False
            for task in list(pending):
                if not all(dep in resolved for dep in task["depends"]):
                    continue
                pending.remove(task)
                progress = True
                state = states[task["id"]]
                if state.get("state") != "completed" or not state.get("receipt"):
                    continue
                try:
                    receipt = validate(task, state["receipt"]["path"], plan["provenance"], resolved)
                    state["receipt"] = receipt
                    resolved[task["id"]] = receipt
                except (ValueError, OSError, KeyError, AssertionError, zipfile.BadZipFile) as error:
                    state.update(state="failed", error=f"report revalidation failed: {error}")
                    errors.append({"task": task["id"], "error": str(error)})
            if not progress:
                break
        for task in pending:
            if states[task["id"]].get("state") == "completed":
                states[task["id"]].update(state="blocked", error="dependency failed revalidation")
    report = summarize(tasks, states)
    report["verification_errors"] = errors
    report["plan_sha256"] = file_hash(output / "plan.json")
    report["artifacts"] = {name: state.get("receipt") for name, state in states.items()
                           if state.get("state") == "completed"}
    write_json(output / "report.json", report)
    rows = []
    for method in METHODS:
        for seed in range(5):
            model = states.get(model_id(method, seed), {}).get("receipt", {})
            development = states[f"development-{method}-{seed}"]
            evaluation = development.get("receipt", {})
            rows.append({"method": LABELS[method], "seed_or_random_block": seed,
                         "model_path": model.get("path"),
                         "checkpoint_sha256": model.get("checkpoint_sha256"),
                         "actual_interactions": model.get("actual_interactions", 0),
                         "total_policy_interactions": model.get("total_policy_interactions", 0),
                         "development_state": development["state"],
                         "development_path": evaluation.get("path"),
                         "sessions": evaluation.get("sessions"),
                         "rollout_seed_base": evaluation.get("seed_base"),
                         "distinct_trace_ids": evaluation.get("distinct_trace_ids"),
                         **{key: evaluation.get("diagnostics", {}).get(key)
                            for key in ("effective_action_rate", "mean_reward_model_score")}})
    with (output / "per-seed.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [report["status"], report["scope"],
             f"Verified models: {report['models_verified']}/25",
             f"Verified development runs: {report['development_runs_verified']}/30",
             f"Verified development sessions: {report['development_sessions_verified']}/600",
             "API calls: 0; formal quality evaluation: NOT RUN", ""]
    for row in report["methods"].values():
        lines.append(f"{row['label']}: models={row['models']}, "
                     f"development_runs={row['development_runs']}, sessions={row['development_sessions']}")
    if report["failures"]:
        lines.extend(["", "FAILED / BLOCKED:"])
        lines.extend(f"{item['task']}: {item['error']}" for item in report["failures"])
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    marker = output / f"{DONE}.json"
    if report["status"] == DONE:
        write_json(marker, {"status": DONE, "models": 25, "development_runs": 30,
                            "development_sessions": 600, "api_calls": 0,
                            "plan_sha256": report["plan_sha256"],
                            "report_sha256": file_hash(output / "report.json")})
    elif marker.exists():
        marker.unlink()  
    print("\n".join(lines), flush=True)
    return report
