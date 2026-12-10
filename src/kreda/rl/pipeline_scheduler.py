
from __future__ import annotations

import json
import os
import subprocess
import time
import zipfile
from collections import Counter
from pathlib import Path

from kreda.rl.extra_seed_runner import sample_resources
from kreda.rl.io import write_json
from kreda.rl.pipeline_artifacts import ready, validate
from kreda.rl.pipeline_plan import command
from kreda.rl.pipeline_processes import claims, process_table


def requirements(task):
    if task['kind'] == 'train' and task.get('atena_env_processes') == 1:
        return 1, 20
    if task['kind'] == 'train' and task.get('dora_workers') == 1:
        return 1, 10
    if task['kind'] == 'train' and task.get('atena_env_processes') == 24:
        return 25, 52  
    if task['kind'] == 'train' and task.get('dora_workers') == 24:
        return 27, 38
    if task['kind'] == 'train' and task.get('atena_env_processes') == 16:
        return 17, 44  
    if task['kind'] == 'train' and task.get('dora_workers') == 16:
        return 19, 30  
    if (task["kind"] == "train" and task["method"] == "atena"
            and task.get("execution_backend") == "cached-v2"):
        return 8, 28
    if task["kind"] == "train":
        return {"grade": (12, 20), "terminal": (12, 20),
                "dora": (6, 10), "atena": (1, 20)}[task["method"]]
    return 1, {"atena": 12, "dora": 8}.get(task["method"], 5)


def admission(task, active, sample, *, cpu_limit=28):
    cpus, gib = requirements(task)
    reserved = sum(requirements(other)[0] for other in active)
    if len(active) >= 6:
        return "waiting for six-job capacity"
    if max(reserved, sample["cores"]) + cpus > cpu_limit:
        return (f"waiting for CPU: reserved={reserved}, measured={sample['cores']:.1f}, "
                f"new={cpus}, limit={cpu_limit}")
    if sample["available_gib"] < gib + 4:
        return f"waiting for memory: need {gib + 4} GiB headroom"
    train = [other for other in active if other["kind"] == "train"]
    family = lambda method: "grade" if method == "terminal" else method
    key = family(task["method"])
    caps = {"grade": 2, "atena": 2, "dora": 4}
    if task["kind"] == "train" and sum(family(t["method"]) == key for t in train) >= caps[key]:
        return f"waiting for {key} training capacity"
    return None


def atomic_status(path, states):
    temporary = Path(path).with_suffix(".json.tmp")
    write_json(temporary, states)
    temporary.replace(path)


def occupied_cpus(active_names, states, external):
    used = set()
    for name in active_names:
        used.update((states[name].get("attempts") or [{}])[-1].get("affinity", []))
        affinity = external.get(name, {}).get("affinity", [])
        if len(affinity) < 28:
            used.update(affinity)
    return used


def task_priority(task):
    restarting = ((task.get("fresh_native") or task.get("fresh_atena"))
                  and task["method"] in {"atena", "dora"}
                  and task["kind"] == "train" and task["seed"] == 0)
    return (not restarting, task["kind"] != "development", task["seed"],
            task["method"] not in {"dora", "atena"})


def run_graph(tasks, output, protocol, *, python,
              validate_fn=validate, ready_fn=ready, command_fn=command,
              resource_probe=sample_resources, process_probe=None,
              poll_seconds=5, warmup_seconds=60, retry_failed=False, use_affinity=False,
              cpu_limit=28, admission_fn=admission, share_native_cpus=False):
    if not isinstance(cpu_limit, int) or cpu_limit < 1:
        raise ValueError("CPU limit must be a positive integer")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    indexed = {task["id"]: task for task in tasks}
    if len(indexed) != len(tasks):
        raise ValueError("duplicate task ID")
    unseen = {task["id"]: set(task["depends"]) for task in tasks}
    visited = set()
    while unseen:
        next_nodes = {name for name, deps in unseen.items() if deps <= visited}
        if not next_nodes:
            raise ValueError("missing/cyclic dependency")
        visited |= next_nodes
        unseen = {name: deps for name, deps in unseen.items() if name not in next_nodes}
    status_path = output / "status.json"
    states = json.loads(status_path.read_text()) if status_path.exists() else {
        task["id"]: {"state": "pending", "attempts": [], "attempt_limit": 2} for task in tasks}
    if set(states) != set(indexed):
        raise ValueError("saved task graph differs")
    for state in states.values():
        if retry_failed and state["state"] in {"failed", "blocked"}:
            state["attempt_limit"] = len(state.get("attempts", [])) + 2
            state["state"] = "pending"
        elif state["state"] != "failed":
            state["state"] = "pending"
        state.pop("receipt", None)  
    resolved, running, rejected = {}, {}, set()
    probe = process_probe or (lambda tasks, states: claims(tasks, states, process_table()))
    environment = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[key] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    next_launch, next_notice = time.monotonic(), 0.
    available_cpus = sorted(os.sched_getaffinity(0))[:cpu_limit] if use_affinity else []
    atomic_status(status_path, states)
    try:
        while True:
            external = probe(tasks, states)
            for name, (child, stream) in list(running.items()):
                rc = child.poll()
                if rc is not None:
                    stream.close()
                    states[name]["attempts"][-1].update(returncode=rc, finished=time.time())
                    del running[name]
            eligible = []
            for task in tasks:
                name, state = task["id"], states[task["id"]]
                if name in resolved:
                    continue
                if not all(dep in resolved for dep in task["depends"]):
                    state["state"] = ("blocked" if any(states[d]["state"] in {"failed", "blocked"}
                                                       for d in task["depends"]) else "pending")
                    continue
                paths = [a["path"] for a in reversed(state.get("attempts", []))]
                paths.extend(task["candidates"])
                for candidate in dict.fromkeys(paths):
                    if (name, candidate) in rejected or not ready_fn(candidate, task["kind"]):
                        continue
                    try:
                        receipt = validate_fn(task, Path(candidate), protocol, resolved)
                    except (ValueError, OSError, KeyError, AssertionError, zipfile.BadZipFile) as error:
                        rejected.add((name, candidate))
                        state.setdefault("rejected", []).append({"path": candidate, "reason": str(error)})
                        print(f"{name}: rejected artifact {candidate}: {error}", flush=True)
                    else:
                        resolved[name] = receipt
                        state.update(state="completed", receipt=receipt, verified_at=time.time())
                        state.pop("waiting_reason", None)
                        print(f"{name}: VERIFIED {candidate}", flush=True)
                        break
                if name in resolved:
                    continue
                if name in running or name in external:
                    state.update(state="running" if name in running or external[name]["active"]
                                 else "waiting_external_queue")
                    if name in external:
                        state["external"] = external[name]
                    continue
                if task["kind"] == "source":
                    state.update(state="failed", error="required PPO checkpoint missing or invalid")
                    continue
                if len(state.get("attempts", [])) >= state.get("attempt_limit", 2):
                    state.update(state="failed", error="attempts exhausted without a valid artifact")
                    continue
                state["state"] = "pending"
                eligible.append(task)
            active_names = set(running) | {name for name, info in external.items() if info["active"]}
            active = [indexed[name] for name in active_names]
            if eligible and time.monotonic() >= next_launch:
                sample = resource_probe()
                with (output / "resources.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"time": time.time(), "active": sorted(active_names),
                                             "cpu_limit": cpu_limit,
                                             "reserved_cores": sum(requirements(t)[0] for t in active),
                                             **sample}) + "\n")
                
                eligible.sort(key=task_priority)
                for task in eligible:
                    name, state = task["id"], states[task["id"]]
                    reason = admission_fn(task, active, sample, cpu_limit=cpu_limit)
                    if reason:
                        state["waiting_reason"] = reason
                        continue
                    number = len(state["attempts"]) + 1
                    destination = output / "attempts" / name / f"attempt-{number:02d}"
                    if destination.exists():
                        raise ValueError(f"untracked output exists; refusing overwrite: {destination}")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    args = command_fn(task, resolved, destination, python=python)
                    affinity = []
                    if use_affinity:
                        if share_native_cpus and task["method"] in {"atena", "dora"}:
                            affinity = available_cpus.copy()
                        else:
                            used = occupied_cpus(active_names, states, external)
                            count = requirements(task)[0]
                            affinity = [cpu for cpu in available_cpus if cpu not in used][:count]
                            if len(affinity) != count:
                                state["waiting_reason"] = "waiting for inherited CPU affinity slots"
                                continue
                        args = ["taskset", "--cpu-list", ",".join(map(str, affinity)), *args]
                    log = output / "logs" / f"{name}-attempt-{number:02d}.log"
                    attempt = {"path": str(destination), "command": args, "log": str(log),
                               "started": time.time(), "affinity": affinity, "admission": sample}
                    state["attempts"].append(attempt)
                    state["state"] = "launching"
                    atomic_status(status_path, states)  
                    stream = log.open("a", encoding="utf-8")
                    try:
                        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=stream,
                                                 stderr=subprocess.STDOUT, env=environment,
                                                 start_new_session=os.name != "nt")
                    except OSError as error:
                        stream.close()
                        attempt.update(error=str(error), finished=time.time())
                        state["state"] = "pending"
                    else:
                        attempt["pid"] = child.pid
                        state.update(state="running", pid=child.pid)
                        state.pop("waiting_reason", None)
                        running[name] = child, stream
                        print(f"{name}: STARTED pid={child.pid}, attempt={number}", flush=True)
                    next_launch = time.monotonic() + warmup_seconds
                    break
            atomic_status(status_path, states)
            if time.monotonic() >= next_notice:
                print("PIPELINE heartbeat " + json.dumps(Counter(s["state"] for s in states.values())),
                      flush=True)
                next_notice = time.monotonic() + 60
            if not running and all(s["state"] in {"completed", "failed", "blocked"} for s in states.values()):
                return states
            time.sleep(poll_seconds)
    finally:
        
        
        for _, stream in running.values():
            stream.close()
        atomic_status(status_path, states)
