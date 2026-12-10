

from __future__ import annotations

import multiprocessing
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from kreda.rl.io import write_json

_DATA = None


def cpu_budget(*, cgroup=Path("/sys/fs/cgroup"), affinity_count=None):
    
    if affinity_count is None:
        affinity_count = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
    budget = float(affinity_count)
    if (cgroup / "cpu.max").is_file():
        quota, period = (cgroup / "cpu.max").read_text().split()
        if quota != "max":
            budget = min(budget, int(quota) / int(period))
    else:
        for folder in (cgroup / "cpu", cgroup / "cpu,cpuacct"):
            if (folder / "cpu.cfs_quota_us").is_file():
                quota = int((folder / "cpu.cfs_quota_us").read_text())
                period = int((folder / "cpu.cfs_period_us").read_text())
                if quota > 0:
                    budget = min(budget, quota / period)
    return budget


def _initialize(traces, pairs, labels, epochs, threads):
    import torch

    global _DATA
    if any(t.split not in {"train", "validation"} for t in traces):
        raise ValueError("workers accept only training/validation traces")
    if any(p["split"] not in {"train", "validation"} for p in pairs):
        raise ValueError("workers accept only training/validation pairs")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _DATA = traces, pairs, labels, epochs, threads


def _fit_one(config, seed, path, log):
    import torch

    from kreda.rl.learning import fit_reward

    traces, pairs, labels, epochs, threads = _DATA
    state = {
        "config": config["name"],
        "seed": seed,
        "pid": os.getpid(),
        "started": time.time(),
        "status": "running",
        "torch_threads": threads,
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    write_json(log.with_suffix(".json"), state)
    with (
        log.open("w", encoding="utf-8", buffering=1) as stream,
        redirect_stdout(stream),
        redirect_stderr(stream),
    ):
        try:
            fit_reward(
                traces,
                pairs,
                labels,
                path,
                epochs=epochs,
                seed=seed,
                evaluate_test=False,
                progress=True,
                threads=threads,
                **{k: v for k, v in config.items() if k != "name"},
            )
            state["status"] = "completed"
            return str(path)
        except BaseException as exc:
            state.update(status="failed", error=str(exc))
            traceback.print_exc()
            raise
        finally:
            state.update(finished=time.time(), torch_threads=torch.get_num_threads())
            write_json(log.with_suffix(".json"), state)


def fit_jobs(pending, *, data, jobs, threads, completed):
    
    if not pending:
        return
    keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    old = {key: os.environ.get(key) for key in keys}
    os.environ.update({key: str(threads) for key in keys})
    try:
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(pending)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize,
            initargs=(*data, threads),
        ) as executor:
            futures = [executor.submit(_fit_one, *job) for job in pending]
            try:
                for future in as_completed(futures):
                    completed(Path(future.result()))
            except BaseException:
                for future in futures:
                    future.cancel()
                
                raise
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
