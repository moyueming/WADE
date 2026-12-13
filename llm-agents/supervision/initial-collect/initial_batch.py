import gzip
import hashlib
import json
import os
import tarfile
from functools import partial
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener


CANARY = "ffd227d2eb10d2ae407927e9df232b73bd740e2b3b10f313b99b8048341953c0"
PILOT = {"train": 72, "validation": 12, "test": 12}
TOTAL = {"train": 750, "validation": 125, "test": 125}
PILOT_SIZE = sum(PILOT.values())


def schedule():
    rows = []
    for counts in (PILOT, {k: TOTAL[k] - PILOT[k] for k in TOTAL}):
        for split, count in counts.items():
            for j in range(count):
                n = len(rows)
                if n < PILOT_SIZE:
                    a, b = 100 + n, 300 + n
                else:
                    a = 10000 + 2*n
                    b = a + 1
                sources = [a, b] if j % 6 == 5 else [a]
                rows.append(dict(slot=n, split=split, depth=(5, 10)[j % 2], sources=sources,
                                 branches=[[a, 0], [sources[-1], 1]]))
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


def import_pilot(pilot, out, meta):
    raw = (pilot/"schedule.json").read_bytes()
    old = json.loads(raw)
    done = json.loads((pilot/"complete.json").read_bytes())
    if (done["schedule"] != hashlib.sha256(raw).hexdigest()
            or old["slots"] != meta["slots"][:PILOT_SIZE]
            or any(old[k] != meta[k] for k in ("canary", "policy", "dataset", "config"))
            or set(done["hashes"]) != {str(i) for i in range(PILOT_SIZE)}
            or done["hashes"]["0"] != meta["canary"]):
        raise ValueError("incompatible pilot batch")
    for slot in old["slots"]:
        i = slot["slot"]
        name = f"pair-{i:03d}.json.gz"
        data = (pilot/name).read_bytes()
        h = hashlib.sha256(data).hexdigest()
        if h != done["hashes"][str(i)]:
            raise ValueError(f"pilot hash mismatch: {name}")
        if i:
            receipt = f"pair-{i:03d}.sha256"
            if ((pilot/receipt).read_text().strip() != h
                    or json.loads(gzip.decompress(data))["selection"] != slot):
                raise ValueError(f"pilot receipt or selection mismatch: {name}")
        commit(out/name, data)
        if i:
            commit(out/receipt, h.encode())


def export_batch(out, hashes):
    if set(hashes) != set(range(sum(TOTAL.values()))):
        raise ValueError("incomplete initial batch")
    schedule_hash = hashlib.sha256((out/"schedule.json").read_bytes()).hexdigest()
    commit(out/"complete.json", encode(dict(hashes=hashes, schedule=schedule_hash)))
    archive = out/"initial-1000-v1.tar"
    tmp = archive.with_suffix(".tar.partial")
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for name in ["complete.json", "schedule.json", *(f"pair-{n:03d}.json.gz" for n in sorted(hashes))]:
            info = tarfile.TarInfo(name)
            info.size = (out/name).stat().st_size
            with (out/name).open("rb") as stream:
                tar.addfile(info, stream)
    tmp.replace(archive)
    return archive


def main():
    import yaml
    import gate
    import initial_prepare
    from gate import Execution, GalaxyStore, check, file_hash

    start = monotonic()
    out = Path("/batch")
    source = Path("/result/initial-pair.json.gz")
    receipt = source.with_name("initial-pair.sha256")
    canary = os.environ.get("WADE_INITIAL_CANARY_SHA256") or (
        receipt.read_text().strip() if receipt.is_file() else CANARY
    )
    if file_hash(source) != canary:
        raise ValueError("unexpected canary")
    with gzip.open(source, "rt", encoding="utf8") as f:
        ref = json.load(f)
    if (ref["protocol"], ref["model"], ref["split"], ref["lineage_seed"], ref["prefix_length"]) != (
            "initial-pair-v1", "qwen35-9b", "train", 8110000, 5):
        raise ValueError("wrong initial pair for slot 0")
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
    slots = schedule()
    count = len(slots)
    gate.pair = partial(initial_prepare.pair, index_limit=10000 + 2*count)
    meta = dict(slots=slots, canary=canary, policy=ref["service_id"],
                dataset=ref["dataset_sha256"], config=file_hash(cfgpath),
                collector=file_hash(Path(__file__)), sampler=file_hash(Path(initial_prepare.__file__)))
    pilot = Path("/pilot-batch")
    if pilot.is_dir():
        meta["pilot_sha256"] = file_hash(pilot/"complete.json")
    commit(out/"schedule.json", encode(meta))
    if pilot.is_dir():
        import_pilot(pilot, out, meta)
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
    hashes = {0: canary}
    new = 0
    for slot in slots[1:]:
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
            body = dict(model="qwen35-9b", messages=messages, seed=seed, max_tokens=64,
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
            engine = Execution(store, "aewo", policy_version="frozen-9b")
            store._wade_execution = engine
            try:
                row = gate.pair(store, cfg, choose, idx, slot["depth"])
            finally:
                del store._wade_execution
            lineages.append(dict(index=idx, record=row, metrics=engine.report(),
                                 replay=check(store, cfg, [(idx, row)])))
        if calls != (40-slot["depth"])*len(lineages):
            raise ValueError("wrong local call count")
        bundle = dict(protocol="initial-batch-v1", selection=slot, lineages=lineages,
                      local_calls=calls, external_calls=0, elapsed_seconds=monotonic()-before)
        raw = gzip.compress(encode(bundle), mtime=0)
        h = hashlib.sha256(raw).hexdigest()
        commit(dest, raw)
        commit(receipt, h.encode())
        hashes[n] = h
        new += 1
        print(f"PAIR_COLLECTED {n+1}/{count} split={slot['split']} local_calls={calls}", flush=True)
    archive = export_batch(out, hashes)
    print(f"INITIAL_COLLECTION_OK candidates={count} new={new} reused={count-new} expert_calls=0",
          f"archive={archive.name} sha256={file_hash(archive)}",
          "wall_seconds_this_run=", round(monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
