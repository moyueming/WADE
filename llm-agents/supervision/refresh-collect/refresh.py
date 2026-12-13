import json
import math
import os
import tarfile
from functools import partial
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, build_opener


CHECKPOINT = "11ab5de524bf8e1ebcbd26597ec82f46a16ab7abbbfe16e4463f9469812c237c"
ADAPTER = "68bcd2f721072216ae5261529919dc36e221d277770db920192a900ac917c130"
CONFIG = "c22a630bc0d90bde9dcce2141bfbc668a6a0c8e1f6fc3a034d36b995eb81c535"
MODEL = "wade-qwen35-9b-group016"
MASKED_STORE = "5fd699bc16742b5033428367f2d4816dc9bfb7f2502bba67d3fb5f8d90298df0"


def source(setup, seal):
    if setup["files"]["/job/galaxy_store.py"] == MASKED_STORE:
        if seal["checkpoint_sha256"] == CHECKPOINT:
            raise ValueError("archived checkpoint cannot belong to a masked run")
        return seal["checkpoint_sha256"], seal["adapter_sha256"], seal["adapter_config_sha256"]
    return CHECKPOINT, ADAPTER, CONFIG


def schedule():
    slots = []
    for split, count in (("train",750), ("validation",125), ("test",125)):
        for j in range(count):
            n = len(slots)
            i = 20000 + 2*n
            ids = [i,i+1] if j%6 == 5 else [i]
            slots.append(dict(slot=n, split=split, depth=(5,10)[j%2], sources=ids,
                              branches=[[i,0],[ids[-1],1]]))
    return slots


def main():
    import yaml
    import gate
    import initial_batch as batch
    from prepare import pair
    from kreda.rl.io import file_hash, digest
    start = monotonic()
    out = Path("/out")
    seal = json.loads(Path("/phase/refresh-required.json").read_bytes())
    setup = json.loads(Path("/phase/setup.json").read_bytes())
    checkpoint, adapter, config = source(setup, seal)
    expected = dict(groups=16, updates=320, status="awaiting_refresh", checkpoint_sha256=checkpoint,
                    adapter_sha256=adapter, adapter_config_sha256=config, protocol=digest(setup))
    if not all(seal.get(k) == v for k,v in expected.items()):
        raise ValueError("group-16 seal or training setup mismatch")
    if json.loads(Path("/model/merge-receipt.json").read_bytes())["adapter"] != adapter:
        raise ValueError("merged adapter differs from group 16")
    csv = Path("/galaxy/galaxies.csv")
    cfg = yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    if (cfg, file_hash(csv), os.environ["IMAGE_ID"]) != (setup["config"], setup["csv"], setup["image"]):
        raise ValueError("training data/config/image mismatch")
    http = build_opener(ProxyHandler({}))
    base = "http://127.0.0.1:8000/v1"
    with http.open(base+"/models",timeout=20) as resp:
        if [m["id"] for m in json.load(resp)["data"]] != [MODEL]:
            raise ValueError("wrong policy service")
    store = gate.GalaxyStore.from_csv(csv, n_bins=cfg["n_bins"])
    slots = schedule()
    family = "wade-refresh-016-masked-v1"
    meta = dict(protocol=family, slots=slots, policy=adapter, model=MODEL, seal=seal,
                dataset=setup["csv"], context=cfg["context"], image=setup["image"],
                histogram_edges={k:[v if math.isfinite(v) else None for v in vs]
                                 for k,vs in store.serializable_bin_edges().items()},
                scripts={p.name:file_hash(p) for p in Path("/job").glob("*.py")})
    batch.commit(out/"schedule.json",batch.encode(meta))
    gate.pair = partial(pair,index_limit=22000)
    hashes = {}
    print("REFRESH_START candidates=1000 reused_initial=0 expert_calls=0",flush=True)
    batch.collect(slots,1000,out,store,cfg,http,base,MODEL,adapter,family,hashes,
                  gate.Execution,gate.check,file_hash,gate.pair)
    if set(hashes) != set(range(1000)):
        raise ValueError("incomplete refresh batch")
    batch.commit(out/"complete.json",batch.encode(dict(hashes=hashes,schedule=file_hash(out/"schedule.json"))))
    archive = out/"refresh-016-1000-v1.tar"
    partial_tar = archive.with_suffix(".partial")
    with tarfile.open(partial_tar,"w") as t:
        for name in ["complete.json","schedule.json",*(f"pair-{n:03d}.json.gz" for n in range(1000))]:
            t.add(out/name,arcname=name)
    partial_tar.replace(archive)
    print("REFRESH_EXPORT_OK", archive.name, file_hash(archive), "expert_calls=0",
          "wall_seconds_this_run=",round(monotonic()-start),flush=True)


if __name__=="__main__":
    main()
