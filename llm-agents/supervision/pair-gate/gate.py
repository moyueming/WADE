import gzip
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from kreda.envs.aewo import Execution
from kreda.envs.galaxy_store import GalaxyStore
from kreda.rl.io import digest, file_hash
try:
    from tools.kreda_feedback_4x8.prepare import pair
except ModuleNotFoundError as exc:
    if exc.name != "tools.kreda_feedback_4x8":
        raise
    from prepare import pair


def check(store, cfg, inputs):
    reports = []
    for mode in ("independent", "exact", "aewo"):
        engine = Execution(store, mode, policy_version="frozen-9b")

        def replay(item):
            i, old = item
            saved = {r["sampling_seed"]: r for b in old["branches"] for r in b}

            def choose(msg, seed):
                r = saved[seed]
                if msg != r["messages"]:
                    raise ValueError(f"{mode}: observation mismatch {i}/{seed}")
                return r["raw"], r["usage"]

            got = pair(store, cfg, choose, i, old["prefix_length"])
            if any(got[k] != old[k] for k in got):
                raise ValueError(f"{mode}: recorded evidence mismatch for pair {i}")

        store._wade_execution = engine
        try:
            with ThreadPoolExecutor(len(inputs)) as pool:
                list(pool.map(replay, inputs))
        finally:
            del store._wade_execution
        report = engine.report()
        logical = sum(r["evidence"] is not None for _, p in inputs for b in p["branches"] for r in b)
        if not logical or report["logical_steps"] != logical or not report["physical_scans"]:
            raise ValueError(f"{mode}: request accounting mismatch")
        if mode == "aewo" and not sum(report[k] for k in ("exact_hits", "shared_requests", "rollups")):
            raise ValueError("no optimized path exercised")
        print("MODE_OK", mode, "logical_steps", logical, "physical_scans", report["physical_scans"],
              "shared_requests", report["shared_requests"], flush=True)
        reports.append(report)
    return reports


def main():
    cfg = yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    csv = Path("/galaxy/galaxies.csv")
    snapshot = file_hash(csv)
    hashes = ("fa51129fb68566a3ca690c4df2e6edff3beec2da5619078b561856e9b13071c8",
              "9129395612e0281301816f480e5db99b172e203737d1c4e17f74f16a207f7126")
    inputs = []
    for i, checksum in enumerate(hashes):
        rec = json.loads((Path("/refs")/f"pair-{i}.json").read_bytes())
        if digest(rec) != checksum or rec["dataset_sha256"] != snapshot:
            raise ValueError("wrong rehearsal or Galaxy snapshot")
        inputs.append((i, rec))
    out = Path("/result")
    reference = GalaxyStore.from_csv(csv, n_bins=cfg["n_bins"], replay_v1=True)
    reports = check(reference, cfg, inputs)
    del reference
    (out/"reference-gate.json").write_text(json.dumps(reports))
    print("REFERENCE_MODES_OK", flush=True)
    http = build_opener(ProxyHandler({}))
    url = "http://127.0.0.1:8103/v1"
    with http.open(url+"/models", timeout=10) as resp:
        if "qwen35-9b" not in [m["id"] for m in json.load(resp)["data"]]:
            raise ValueError("wrong local service")
    calls = 0

    def choose(msg, seed):
        nonlocal calls
        body = dict(model="qwen35-9b", messages=msg, temperature=.7, top_p=1., top_k=-1,
                    max_tokens=64, seed=seed, chat_template_kwargs={"enable_thinking": False})
        req = Request(url+"/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with http.open(req, timeout=180) as resp:
            ans = json.load(resp)
        if ans.get("model") != body["model"]:
            raise ValueError("wrong returned model")
        calls += 1
        print("LOCAL_DECISION", calls, "/35", flush=True)
        return ans["choices"][0]["message"]["content"], ans.get("usage")

    store = GalaxyStore.from_csv(csv, n_bins=cfg["n_bins"])
    engine = Execution(store, "aewo", policy_version="frozen-9b")
    store._wade_execution = engine
    start = monotonic()
    row = pair(store, cfg, choose, 100, 5)
    del store._wade_execution
    metrics = engine.report()
    if calls != 35:
        raise ValueError("unexpected local call count")
    validation = check(store, cfg, [(100, row)])
    row.update(protocol="initial-pair-v1", split="train", purpose="initial-supervision-candidate",
               dataset_sha256=snapshot, model="qwen35-9b", serving_image=os.environ["SERVING_IMAGE"],
               service_id=os.environ["SERVING_ID"], model_config_sha256=os.environ["MODEL_CONFIG_HASH"],
               histogram_edges={k:[v if math.isfinite(v) else None for v in vs]
                                for k,vs in store.serializable_bin_edges().items()},
               source_hashes={str(p):file_hash(p) for p in sorted(Path("/job").glob("*.py"))},
               elapsed_seconds=monotonic()-start, metrics=metrics, replay=validation,
               expert_calls=0, local_calls=calls)
    dest = out/"initial-pair.json.gz"
    with gzip.open(out/"pair.partial.gz", "wt", encoding="utf8") as f:
        json.dump(row, f, allow_nan=False)
    (out/"pair.partial.gz").rename(dest)
    (out/"initial-pair.sha256").write_text(file_hash(dest))
    print("PAIR_EXPORT_OK" if row["divergent_evidence"] else "NO_DIVERGENCE_DO_NOT_JUDGE",
          "sha256="+file_hash(dest), "expert_calls=0", flush=True)


if __name__ == "__main__":
    main()
