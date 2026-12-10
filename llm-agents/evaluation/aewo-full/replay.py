import gc
import hashlib
import json
import math
import os
import platform
import sys
import tarfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter

import gymnasium
import numpy
import pandas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from kreda.envs.aewo import Execution
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.envs.galaxy_store import GalaxyStore
from kreda.rl.evidence import EvidenceExtractor
from tools.kreda_llm_pilot.run import compact


CSV = ROOT / "data/galaxy/galaxies.csv"
ARCHIVE = ROOT / "server-results/grpo-execution-final-20261125/9b-grpo-execution-final50.tar.gz"
MODES = ("independent", "exact", "aewo")
MODEL = "qwen35-9b-grpo-execution-final"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(name, row):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def matches(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(matches(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, (float, int)) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def read_traces():
    traces = []
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        manifest = json.load(tar.extractfile("final50.json"))
        assert len(manifest["files"]) == 50 and manifest["model"] == MODEL
        for i in range(1, 51):
            name = f"trace-{i:03d}.jsonl"
            blob = tar.extractfile(name).read()
            assert hashlib.sha256(blob).hexdigest() == manifest["files"][name]
            start, *steps, end = map(json.loads, blob.splitlines())
            assert start["seed"] == 31000+i and start["model"] == MODEL and end["decisions"] == len(steps) == 20
            for j, r in enumerate(steps, 1):
                assert r["step"] == j and r["request"]["seed"] == start["seed"]*100+j
                obs = json.loads(r.pop("request")["messages"][-1]["content"])
                r["observation"] = (obs["legal_ids"], obs["populations"])
            traces.append((start, steps, end))
    return traces


def replay(engine, trace, gate):
    start, steps, end = trace
    session = engine.session()
    session.capture = True
    env = GalaxyEDAEnv(session, max_candidates=start["config"]["max_candidates"], max_steps=20, allow_stop=False)
    gate.wait(timeout=90)
    env.reset(seed=start["seed"])
    ev = EvidenceExtractor(session)
    calls = valid = 0
    try:
        for r in steps:
            tag = (start["seed"], r["step"], engine.mode)
            legal, obs = r["observation"]
            assert env.action_masks().nonzero()[0].tolist() == legal, tag
            assert matches(compact([ev.region(c) for c in env.candidates]), obs), tag
            session.decision_ready()
            session.decision_made()
            try:
                a = json.loads(r["raw"])
            except (TypeError, ValueError):
                a = None
            if type(a) is int and a in legal:
                info = env.step(a)[-1]
                assert (info["outcome"], info["action"]) == (r["outcome"], r["action"]), tag
                assert matches([ev.region(c).model_dump(mode="json") for c in env.candidates], r["evidence"]), tag
                calls += 1
                valid += int(info["outcome"] == "valid")
            else:
                assert r["outcome"] == "invalid_output" and not r["evidence"], tag
        assert (calls, valid) == (end["tool_calls"], end["effective"])
    finally:
        with engine.cv:
            session.active = False
            engine.cv.notify_all()


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    with (HERE/"trials.jsonl").open("x", encoding="utf8") as stream:
        hashes = [file_hash(p) for p in (CSV, ARCHIVE)]
        assert hashes == ["4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072",
                          "611b5ea788da992349ad95ed8197e1b9c998347975396e47fd1e6b5988029924"]
        traces = read_traces()
        store = GalaxyStore.from_csv(CSV, n_bins=10)
        assert all(t[0]["root_rows"] == len(store._frame) == 2616449 for t in traces)
        write("protocol.json", dict(hashes=hashes, script_sha256=file_hash(Path(__file__)), rows=len(store._frame),
              sessions=50, decisions=1000, workers=[1,4,8], repeats=3, modes=MODES, cache_bytes=8<<20,
              schedule="ascending seeds in fixed waves, barrier at wave entry, closed-loop steps; no LLM think time",
              primary="measured_work_seconds", secondary="wall_seconds including evidence verification",
              python=sys.version, platform=platform.platform(), cpu=platform.processor(),
              libraries=[numpy.__version__, pandas.__version__, gymnasium.__version__], pid=os.getpid()))
        trials = []
        reference = None
        for rep in range(3):
            for w in (1,4,8):
                for mode in MODES[rep:] + MODES[:rep]:
                    gc.collect()
                    engine = Execution(store, mode, capacity=8<<20, wait_ms=2., policy_version=MODEL)
                    st = dict(completed_trials=len(trials), total_trials=27, workers=w, repeat=rep+1, mode=mode)
                    write("progress.json", dict(**st, sessions_verified=0))
                    t0 = perf_counter()
                    with ThreadPoolExecutor(w) as pool:
                        for offset in range(0, 50, w):
                            group = traces[offset:offset+w]
                            gate = Barrier(len(group))
                            jobs = [pool.submit(replay, engine, trace, gate) for trace in group]
                            for job in jobs:
                                job.result()
                            write("progress.json", dict(**st, sessions_verified=offset+len(group)))
                    wall = perf_counter()-t0
                    report = engine.report()
                    workload = (report["requests"], report["logical_steps"])
                    assert workload[1] == sum(t[2]["tool_calls"] for t in traces)
                    if reference is None:
                        reference = workload
                    assert workload == reference
                    row = dict(workers=w, repeat=rep+1, wall_seconds=wall, sessions_verified=50, **report)
                    stream.write(json.dumps(row, allow_nan=False)+"\n")
                    stream.flush()
                    trials.append(row)
                    print(f"verified {len(trials)}/27 {mode} workers={w}", flush=True)
        summary = [{**dict(workers=w, mode=m), **{k: median(t[k] for t in trials if t["workers"]==w and t["mode"]==m)
                    for k in ("measured_work_seconds","wall_seconds","physical_scans","exact_hits","shared_requests","rollups")}}
                   for w in (1,4,8) for m in MODES]
        write("summary.json", summary)
        write("progress.json", dict(status="completed", completed_trials=len(trials), total_trials=27))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        write("failure.json", dict(error=traceback.format_exc()))
        raise
