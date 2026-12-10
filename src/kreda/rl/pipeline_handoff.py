
from __future__ import annotations

import json
import os
import re
import signal
import time
from pathlib import Path

from kreda.rl.io import file_hash
from kreda.rl.pidfd_compat import open_pidfd, send_pidfd
from kreda.rl.pipeline_processes import entrypoint_names, option, process_table


def select_processes(processes, project, previous):
    project, previous = Path(project), Path(previous)
    base = project.parent
    root = project / "artifacts/grade/round1-reuse"
    initial, extra = root / "mainline-seed0-v1", root / "mainline-extra-seeds-v1"
    legacy_atena = {initial / "policies/atena", initial / "development/atena",
                    initial / "atena-performance-r7/policy",
                    initial / "atena-performance-r7/development"}
    controllers = {"run_grade_seed0_stage.py": initial,
                   "run_grade_extra_seeds.py": extra,
                   "run_grade_full_pipeline.py": previous}
    shells = {"recover_atena_seed0_r3.sh", "recover_atena_seed0_r4.sh",
              "recover_atena_seed0_r5.sh", "run_atena_seed0_r7.sh",
              "start_atena_and_extra_seeds_r7.sh", "GRADE-start-atena-and-extra-seeds-r7.sh"}

    def published_path(path):
        return path.parent == base or (path.is_relative_to(base)
               and len(path.relative_to(base).parts) >= 3
               and path.relative_to(base).parts[0].startswith("GRADE-code-")
               and path.relative_to(base).parts[1] == "scripts")

    selected = []
    for process in processes:
        if process["pid"] == os.getpid():
            continue
        args = process["argv"]
        scripts = [Path(a) for a in args if a.endswith((".py", ".sh"))]
        names = entrypoint_names(args)
        output = Path(option(args, "--output") or "/__no_output__")
        atena_output = output in legacy_atena
        if output.is_relative_to(previous / "attempts"):
            relative = output.relative_to(previous / "attempts").as_posix()
            atena_output |= bool(re.fullmatch(r"(?:train|development)-atena-[0-4]/attempt-\d+", relative))
        worker = bool({"grade.baselines.atena_worker", "kreda.baselines.atena_worker"} & set(args)) and bool({"train", "evaluate"} & set(args))
        launcher = "grade_baselines.py" in names and bool({"train-atena", "evaluate-atena"} & set(args))
        role = None
        if atena_output and (worker or launcher):
            role = "atena-worker" if worker else "atena-launcher"
        for script in scripts:
            if not published_path(script):
                continue
            if script.name in shells:
                role = "controller"
            if script.name in controllers:
                scope = Path(option(args, "--project") or "/root/autodl-tmp/GRADE")
                destination = option(args, "--output")
                if destination is None and script.name == "run_grade_full_pipeline.py":
                    directory = "train-dev-all-v2" if "--restart-atena" in args else "train-dev-all-v1"
                    destination = scope / "artifacts/grade/round1-reuse" / directory
                if destination is None:
                    continue  
                destination = Path(destination)
                if (scope == project and destination == controllers[script.name]
                        and (script.name != "run_grade_full_pipeline.py" or "run" in args)):
                    role = "controller"
        if role:
            selected.append({**process, "role": role})
    return selected


CONTROLLER_HASHES = {
    "scripts/run_grade_seed0_stage.py": "1d2222d3cde0284133cde93fb2c238b73224448919f8a334874d4acf46f5ad96",
    "src/grade/rl/stage_runner.py": "f7be967ee635a09539abe70693e93f8e255738dad40884bae7d5b0e6361a2feb",
    "scripts/run_grade_extra_seeds.py": "aaacb248aadf7c760b0a5024919c2410fe5200fd53809105c7c15c315cd07f14",
    "src/grade/rl/extra_seed_runner.py": "d91fcfe529095e3a76442a173a53112819e1945a4303bdce0b86c86507ac47ab",
    "scripts/run_grade_full_pipeline.py": "dae3d21ed6a1b1e6fd5cf2c64a9df776550e8108f3e6d1aae703fefee0c99ce0",
    "src/grade/rl/pipeline_scheduler.py": "877842a020fda0af6b334fbe4ff12b8001fd6ad70a6697e797d310d049b7eb54",
}


def check_controllers(selected):
    
    modules = {"run_grade_seed0_stage.py": "stage_runner.py",
               "run_grade_extra_seeds.py": "extra_seed_runner.py",
               "run_grade_full_pipeline.py": "pipeline_scheduler.py"}
    for process in selected:
        if process["role"] != "controller":
            continue
        for arg in process["argv"]:
            script = Path(arg)
            if script.name not in modules:
                continue
            code = script.parent.parent
            for relative in (f"scripts/{script.name}", f"src/grade/rl/{modules[script.name]}"):
                if file_hash(code / relative) != CONTROLLER_HASHES[relative]:
                    raise ValueError(f"unknown controller version; no handoff: {code / relative}")


def same_process(left, right):
    return all(left[key] == right[key] for key in ("pid", "start_ticks", "argv"))


def signal_bound(process, sig, probe=process_table):
    
    try:
        descriptor = open_pidfd(process["pid"])
    except ProcessLookupError:
        return False
    try:
        if not any(same_process(process, current) for current in probe()):
            return False
        try:
            send_pidfd(descriptor, sig)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(descriptor)


def stop_legacy(project, previous, audit, *, probe=process_table, send=signal_bound,
                check=check_controllers, pause=time.sleep, grace_seconds=30):
    selected = lambda: select_processes(probe(), project, previous)
    check(selected())  

    def record(event, **values):
        with Path(audit).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "event": event, **values}) + "\n")

    def stop_phase(controller):
        targets = [p for p in selected() if (p["role"] == "controller") == controller]
        check(targets)
        for process in targets:
            record("selected", process=process)
            sent = send(process, signal.SIGTERM, probe)
            record("SIGTERM", pid=process["pid"], sent=sent)
            print(f"HANDOFF: SIGTERM {process['role']} pid={process['pid']} sent={sent}", flush=True)
        deadline = time.monotonic() + grace_seconds
        remaining = lambda: [p for p in selected() if (p["role"] == "controller") == controller]
        while remaining() and time.monotonic() < deadline:
            pause(1)
        survivors = remaining()
        if survivors and not controller:
            for process in survivors:
                
                sent = send(process, signal.SIGKILL, probe)
                record("SIGKILL", pid=process["pid"], sent=sent)
            deadline = time.monotonic() + 10
            while remaining() and time.monotonic() < deadline:
                pause(1)
            survivors = remaining()
        if survivors:
            raise RuntimeError(f"{'controller' if controller else 'ATENA'} has not exited; "
                               f"new queue not started: {[p['pid'] for p in survivors]}")

    stop_phase(True)
    stop_phase(False)
    if selected():
        raise RuntimeError("legacy process appeared during handoff; new queue not started")
    record("handoff_complete")
    print("ATENA_SWITCH_READY | old_atena_stopped | other_training_workers_preserved", flush=True)
