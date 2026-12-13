import json
import os
from functools import partial
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import gate
import initial_batch as batch
import refresh
import yaml
from prepare import pair
from split import allocate, encode, sha


def main():
    raw=Path("/original/schedule.json").read_bytes()
    sc=json.loads(raw)
    plan=Path("/assignment/plan.json").read_bytes()
    d=json.loads(plan)
    c=int(os.environ["WORKER_CARD"])
    if (d["schedule"]!=sha(raw) or d["owners"]!=allocate(d["existing_prefix"],d["cards"]) or c not in d["cards"]
        or sc["slots"]!=refresh.schedule() or sc["model"]!=refresh.MODEL
        or sc["protocol"]!="wade-refresh-016-masked-v1" or sc["image"]!=os.environ["IMAGE_ID"]
        or sc["scripts"]!={p.name:gate.file_hash(p) for p in Path("/job").glob("*.py")}):
        raise ValueError("worker protocol mismatch")
    csv=Path("/galaxy/galaxies.csv")
    cfg=yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    setup=json.loads(Path("/phase/setup.json").read_bytes())
    checkpoint,adapter,config=refresh.source(setup,sc["seal"])
    if (sc["seal"]["checkpoint_sha256"],sc["policy"],sc["seal"]["adapter_config_sha256"])!=(checkpoint,adapter,config):
        raise ValueError("worker checkpoint mismatch")
    if cfg!=setup["config"] or gate.file_hash(csv)!=sc["dataset"] or sc["seal"]!=json.loads(Path("/phase/refresh-required.json").read_bytes()):
        raise ValueError("changed training inputs")
    if json.loads(Path("/model/merge-receipt.json").read_bytes())["adapter"]!=sc["policy"]:
        raise ValueError("wrong merged model")
    http=build_opener(ProxyHandler({}))
    base="http://127.0.0.1:8000/v1"
    with http.open(base+"/models",timeout=20) as r:
        if [m["id"] for m in json.load(r)["data"]]!=[refresh.MODEL]: raise ValueError("wrong model service")
    out=Path("/out")
    batch.commit(out/"binding.json",encode(dict(plan=sha(plan),card=c,schedule=sha(raw))))
    slots=[s for s,owner in zip(sc["slots"],d["owners"]) if owner==c]
    gate.pair=partial(pair,index_limit=22000)
    hashes={}
    print("SHARD_START",c,"slots",len(slots),flush=True)
    batch.collect(slots,1000,out,gate.GalaxyStore.from_csv(csv,n_bins=cfg["n_bins"]),cfg,http,base,
                  refresh.MODEL,adapter,sc["protocol"],hashes,gate.Execution,gate.check,gate.file_hash,gate.pair)
    print("SHARD_DONE",c,len(hashes),flush=True)


if __name__=="__main__":
    main()
