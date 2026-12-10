
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

from kreda.rl.io import file_hash
from kreda.rl.pipeline_handoff import signal_bound
from kreda.rl.pipeline_processes import option, process_table


def coordinators(processes, code, project, output):
    script = str(Path(code) / "scripts/run_grade_full_pipeline.py")
    project, output = Path(project), Path(output)
    found = []
    for process in processes:
        args = process["argv"]
        if process["pid"] == os.getpid() or script not in args or "run" not in args:
            continue
        scope = Path(option(args, "--project") or "/root/autodl-tmp/GRADE")
        default = "train-dev-all-v2" if "--restart-atena" in args else "train-dev-all-v1"
        destination = Path(option(args, "--output") or scope / "artifacts/grade/round1-reuse" / default)
        if scope == project and destination == output:
            found.append(process)
    return found


def verify_r10_controller(code):
    expected = {
        "scripts/run_grade_full_pipeline.py": "74c32b86c230c821766d0547d72813bc4e05e9d6787c46102e26e70ddfc5e0c9",
        "src/grade/rl/pipeline_scheduler.py": "0c11a691580d0682ef8457819feb447a9929bd1f424bd1c8b57ce13c9bf6a62f",
    }
    for relative, sha in expected.items():
        if file_hash(Path(code) / relative) != sha:
            raise ValueError(f"unverified coordinator shutdown behavior: {Path(code) / relative}")


def stop_coordinator(code, project, output, audit, *, probe=process_table, send=signal_bound,
                     verify=verify_r10_controller, pause=time.sleep, grace_seconds=30):
    selected = coordinators(probe(), code, project, output)
    if selected:
        verify(code)
    for process in selected:
        with Path(audit).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "event": "stop_coordinator_only",
                                     "process": process}) + "\n")
        sent = send(process, signal.SIGTERM, probe)
        print(f"QUEUE_UPGRADE: coordinator pid={process['pid']} SIGTERM sent={sent}; "
              "training workers continue", flush=True)
    deadline = time.monotonic() + grace_seconds
    while coordinators(probe(), code, project, output):
        if time.monotonic() >= deadline:
            raise RuntimeError("old coordinator has not exited; no new queue started")
        pause(1)


def verify_release(code, expected=None):
    code = Path(code).resolve()
    manifest_path = code / "CODE_MANIFEST.json"
    sha = file_hash(manifest_path)
    if expected is not None and sha != expected:
        raise ValueError("saved task-code manifest changed")
    for name, digest in json.loads(manifest_path.read_text()).items():
        path = (code / name).resolve()
        if not path.is_relative_to(code) or file_hash(path) != digest:
            raise ValueError(f"release file changed: {path}")
    return sha


def saved_plan(output):
    output = Path(output).resolve()
    plan = json.loads((output / "plan.json").read_text())
    tasks = plan["tasks"]
    expected = ({f"source-ppo-{s}" for s in range(5)}
                | {f"train-{m}-{s}" for s in range(5) for m in ("grade", "terminal", "atena", "dora")}
                | {f"development-{m}-{s}" for s in range(5)
                   for m in ("ppo", "grade", "terminal", "atena", "dora", "random")})
    if len(tasks) != 55 or {t["id"] for t in tasks} != expected:
        raise ValueError("expected existing 55-node training/development plan")
    if {Path(t["output_root"]).resolve() for t in tasks} != {output}:
        raise ValueError("saved task output does not match this queue")
    codes, projects = {t["code"] for t in tasks}, {t["project"] for t in tasks}
    if len(codes) != 1 or len(projects) != 1:
        raise ValueError("saved tasks must share one code snapshot and project")
    code, project = Path(codes.pop()), Path(projects.pop())
    verify_release(code, plan["provenance"]["code_manifest_sha256"])
    if not (output / "status.json").is_file():
        raise ValueError("existing queue status is missing")
    return plan, code, project
