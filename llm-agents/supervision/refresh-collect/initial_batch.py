import gzip
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener


CANARY = "ffd227d2eb10d2ae407927e9df232b73bd740e2b3b10f313b99b8048341953c0"


def schedule():
    rows = []
    for split, count in (("train", 72), ("validation", 12), ("test", 12)):
        for j in range(count):
            n = len(rows)
            sources = [100+n] + ([300+n] if j % 6 == 5 else [])
            rows.append(dict(slot=n, split=split, depth=(5, 10)[j % 2], sources=sources,
                             branches=[[sources[0], 0], [sources[-1], 1]]))
    return rows


def commit(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"existing receipt differs: {path}")
    else:
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def main(slots=None, provenance=None):
    import yaml
    from gate import Execution, GalaxyStore, check, file_hash, pair

    start = monotonic()
    out = Path("/batch")
    source = Path("/result/initial-pair.json.gz")
    if file_hash(source) != CANARY:
        raise ValueError("unexpected canary")
    with gzip.open(source, "rt", encoding="utf8") as f:
        ref = json.load(f)
    for p, h in ref["source_hashes"].items():
        if file_hash(Path(p)) != h:
            raise ValueError(f"gate source changed: {p}")
    csv = Path("/galaxy/galaxies.csv")
    if (file_hash(csv), os.environ["SERVING_ID"], os.environ["MODEL_CONFIG_HASH"], os.environ["SERVING_IMAGE"]) != (
            ref["dataset_sha256"], ref["service_id"], ref["model_config_sha256"], ref["serving_image"]):
        raise ValueError("frozen source or dataset changed")
    cfgpath = Path("/pilot/configs/kreda/galaxy.yaml")
    cfg = yaml.safe_load(cfgpath.read_text())
    if cfg["context"] != ref["context"]:
        raise ValueError("context changed")
    slots = schedule() if slots is None else slots
    count = len(slots)
    commit(out/"schedule.json", encode(dict(slots=slots, canary=CANARY, policy=ref["service_id"],
           dataset=ref["dataset_sha256"], config=file_hash(cfgpath), collector=file_hash(Path(__file__)),
           **(provenance or {}))))
    commit(out/"pair-000.json.gz", source.read_bytes())
    print(f"CANARY_REUSED 1/{count} external_calls=0", flush=True)
    http = build_opener(ProxyHandler({}))
    base = "http://127.0.0.1:8103/v1"
    with http.open(base+"/models", timeout=10) as resp:
        if [m["id"] for m in json.load(resp)["data"]] != ["qwen35-9b"]:
            raise ValueError("expected original 9B service only")
    store = GalaxyStore.from_csv(csv, n_bins=cfg["n_bins"])
    check(store, cfg, [(100, ref)])
    edges = store.serializable_bin_edges()
    import math
    if {k:[v if math.isfinite(v) else None for v in vs] for k, vs in edges.items()} != ref["histogram_edges"]:
        raise ValueError("histogram changed")
    hashes = {0: CANARY}
    collect(slots[1:], count, out, store, cfg, http, base, "qwen35-9b", "frozen-9b",
            "initial-batch-v1", hashes, Execution, check, file_hash, pair)
    commit(out/"complete.json", encode(dict(hashes=hashes, schedule=file_hash(out/"schedule.json"))))
    totals = f"candidates={count} reused_original=96" if provenance else "candidates=96 new=95"
    print(f"INITIAL_COLLECTION_OK {totals} expert_calls=0 wall_seconds_this_run=",
          round(monotonic()-start), flush=True)


def collect(slots, count, out, store, cfg, http, base, model, policy, protocol, hashes,
            Execution, check, file_hash, pair):
    for slot in slots:
        n = slot["slot"]
        dest = out/f"pair-{n:03d}.json.gz"
        receipt = out/f"pair-{n:03d}.sha256"
        if dest.exists():
            h = file_hash(dest)
            if receipt.exists() and receipt.read_text().strip() == h:
                hashes[n] = h
                print(f"PAIR_REUSED {n+1}/{count}", flush=True)
                continue
            raise ValueError(f"unverified existing pair: {dest}")
        if receipt.exists():
            raise ValueError(f"missing previously committed pair: {dest}")
        calls = 0
        def choose(messages, seed):
            nonlocal calls
            body = dict(model=model, messages=messages, seed=seed, max_tokens=64,
                        temperature=.7, top_p=1., top_k=-1, chat_template_kwargs={"enable_thinking":False})
            req = Request(base+"/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type":"application/json"})
            with http.open(req, timeout=180) as resp:
                answer = json.load(resp)
            if answer["model"] != body["model"]:
                raise ValueError("wrong policy")
            calls += 1
            if calls % 10 == 0:
                print("LOCAL_DECISION slot", n, "calls", calls, flush=True)
            return answer["choices"][0]["message"]["content"], answer["usage"]

        lineages = []
        before = monotonic()
        for idx in slot["sources"]:
            engine = Execution(store, "aewo", policy_version=policy)
            store._wade_execution = engine
            try:
                row = pair(store, cfg, choose, idx, slot["depth"])
            finally:
                del store._wade_execution
            lineages.append(dict(index=idx, record=row, metrics=engine.report(),
                                 replay=check(store, cfg, [(idx, row)])))
        if calls != (40-slot["depth"])*len(lineages):
            raise ValueError("wrong local call count")
        bundle = dict(protocol=protocol, selection=slot, lineages=lineages,
                      local_calls=calls, external_calls=0, elapsed_seconds=monotonic()-before)
        raw = gzip.compress(encode(bundle), mtime=0)
        h = hashlib.sha256(raw).hexdigest()
        commit(dest, raw)
        commit(receipt, h.encode())
        hashes[n] = h
        print(f"PAIR_COLLECTED {n+1}/{count} split={slot['split']} local_calls={calls}", flush=True)


if __name__ == "__main__":
    main()
