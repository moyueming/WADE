
from __future__ import annotations

import json
import os
from pathlib import Path


def option(args, name):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None


def entrypoint_names(args):
    names = {Path(arg).name for arg in args}
    return names | {name.replace("grade", "kreda") for name in names} | {name.replace("kreda", "grade") for name in names}


def process_table(proc=Path("/proc")):
    result = []
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = (path / "cmdline").read_bytes().decode(errors="replace").split("\0")
            stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if stat[0] != "Z":
                result.append({"pid": int(path.name), "ppid": int(stat[1]), "process_state": stat[0],
                               "argv": args, "start_ticks": stat[19],
                               "affinity": sorted(os.sched_getaffinity(int(path.name)))})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def claims(tasks, states, processes):
    
    result = {}
    for task in tasks:
        paths = set(task["candidates"])
        paths.update(a["path"] for a in states[task["id"]].get("attempts", []))
        for process in processes:
            args = process["argv"]
            output = option(args, "--output")
            names = entrypoint_names(args)
            is_worker = ("kreda_rl.py" in names or "kreda_baselines.py" in names
                         or bool({"grade.baselines.atena_worker", "kreda.baselines.atena_worker"} & set(args)))
            if is_worker and output in paths:
                entry = result.setdefault(task["id"], {"active": True, "pids": []})
                entry["active"] = True
                entry["pids"].append(process["pid"])
                entry["path"] = output
                entry["affinity"] = sorted(set(entry.get("affinity", []))
                                           | set(process.get("affinity", [])))
            if task.get("fresh_atena") or task.get("fresh_native"):
                continue  
            queued = False
            if "run_kreda_extra_seeds.py" in names and option(args, "--project") == task["project"]:
                directory = Path(option(args, "--output") or "")
                ids = ({f"train-{m}-{s}" for m in ("grade", "terminal") for s in range(1, 5)}
                       | {f"development-{m}-{s}" for m in ("grade", "terminal", "ppo")
                          for s in range(1, 5)})
                if task["id"] in ids and any(Path(p).is_relative_to(directory)
                                            for p in task["candidates"]):
                    if "--seeds" in args:
                        selected = []
                        for value in args[args.index("--seeds") + 1:]:
                            if not value.isdigit():
                                break
                            selected.append(int(value))
                        if task["seed"] not in selected:
                            continue
                    status = directory / "status.json"
                    mapping = (f"seed{task['seed']}-{task['method']}" if task["kind"] == "train"
                               else f"evaluate-seed{task['seed']}-{task['method']}")
                    previous = json.loads(status.read_text()).get(mapping, {}) if status.exists() else {}
                    queued = previous.get("state", "pending") in {"pending", "running"}
            if "run_grade_seed0_stage.py" in names and task["seed"] == 0:
                directory = Path(option(args, "--output") or "")
                if any(Path(p).is_relative_to(directory) for p in task["candidates"]):
                    status = directory / "status.json"
                    key = task["method"] if task["kind"] == "train" else f"evaluate-{task['method']}"
                    previous = json.loads(status.read_text()).get(key, {}) if status.exists() else {}
                    queued = previous.get("state", "pending") in {"pending", "running"}
            if "run_atena_seed0_r7.sh" in names and task["method"] == "atena" and task["seed"] == 0:
                queued = True
            if "GRADE-start-atena-and-extra-seeds-r7.sh" in names:
                queued = ((task["method"] == "atena" and task["seed"] == 0)
                          or (task["method"] in {"grade", "terminal", "ppo"} and task["seed"] > 0
                              and task["kind"] != "source"))
            if queued:
                entry = result.setdefault(task["id"], {"active": False, "pids": []})
                entry["pids"].append(process["pid"])
    return result
