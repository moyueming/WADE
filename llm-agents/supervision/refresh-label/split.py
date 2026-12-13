import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path


CARDS = (0,1,2,3,4,6,7)
ADAPTER = "68bcd2f721072216ae5261529919dc36e221d277770db920192a900ac917c130"
CK = "11ab5de524bf8e1ebcbd26597ec82f46a16ab7abbbfe16e4463f9469812c237c"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def allocate(done, cards, total=1000):
    if not 0 <= done < total or not cards or len(set(cards))!=len(cards) or not set(cards)<=set(CARDS):
        raise ValueError("invalid prefix or helper cards")
    left = total-done
    head = done+(left+len(cards))//(1+len(cards))
    owners = [5]*head
    owners.extend(cards[j%len(cards)] for j in range(total-head))
    return owners


def plan(batch, dest, cards):
    raw = (batch/"schedule.json").read_bytes()
    sc = json.loads(raw)
    if sc["protocol"] == "wade-refresh-016-masked-v1":
        if sc["policy"] != sc["seal"]["adapter_sha256"] or len(sc["slots"]) != 1000:
            raise ValueError("wrong masked schedule")
    elif (sc["policy"],sc["seal"]["checkpoint_sha256"],sc["protocol"],len(sc["slots"])) != (
            ADAPTER,CK,"wade-refresh-016-v1",1000):
        raise ValueError("wrong reference schedule")
    done = 0
    while (batch/f"pair-{done:03d}.sha256").is_file():
        done += 1
    owners = allocate(done,cards)
    doc = dict(schedule=sha(raw),owners=owners,cards=cards,existing_prefix=done)
    with (dest/"plan.json").open("xb") as f:
        f.write(encode(doc))
    print("PLAN_OK original_prefix=",done,"assigned=",{k:owners.count(k) for k in [5,*cards]},flush=True)


def export(root,dest,doc,sc,raw):
    archive = dest/"refresh-016-1000-v1.tar"
    tmp = archive.with_suffix(".partial")
    hashes = {}
    def add(t,name,data):
        m=tarfile.TarInfo(name)
        m.size=len(data)
        t.addfile(m,io.BytesIO(data))
    with tarfile.open(tmp,"w") as t:
        for i,card in enumerate(doc["owners"]):
            folder = root if card==5 else dest/f"npu{card}"
            name = f"pair-{i:03d}"
            blob = (folder/(name+".json.gz")).read_bytes()
            h = sha(blob)
            if h != (folder/(name+".sha256")).read_text().strip():
                raise ValueError(f"receipt mismatch: {i}")
            row = json.loads(gzip.decompress(blob))
            s = sc["slots"][i]
            if not (s["slot"]==i and row["selection"]==s and row["protocol"]==sc["protocol"]
                    and row["external_calls"]==0 and row["local_calls"]==(40-s["depth"])*len(s["sources"])
                    and [l["index"] for l in row["lineages"]]==s["sources"]):
                raise ValueError(f"invalid slot: {i}")
            hashes[str(i)] = h
            add(t,name+".json.gz",blob)
        add(t,"schedule.json",raw)
        add(t,"complete.json",encode(dict(hashes=hashes,schedule=sha(raw))))
    tmp.replace(archive)
    h=hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    print("REFRESH_EXPORT_OK",archive.name,h.hexdigest(),"pairs=1000 expert_calls=0",flush=True)


def monitor(root,dest):
    doc=json.loads((dest/"plan.json").read_bytes())
    raw=(root/"schedule.json").read_bytes()
    if sha(raw)!=doc["schedule"] or doc["owners"]!=allocate(doc["existing_prefix"],doc["cards"]):
        raise ValueError("parallel plan mismatch")
    old=None
    while True:
        seen={}
        for c in [5,*doc["cards"]]:
            folder=root if c==5 else dest/f"npu{c}"
            got={p.name for p in folder.glob("pair-*.sha256")}
            seen[c]=sum(f"pair-{i:03d}.sha256" in got for i,k in enumerate(doc["owners"]) if k==c)
        if seen!=old:
            print("PARALLEL_PROGRESS",sum(seen.values()),"/ 1000",seen,flush=True)
            old=seen
        if sum(seen.values())==1000: break
        time.sleep(15)
    for c in doc["cards"]:
        if (dest/f"npu{c}"/"binding.json").read_bytes()!=encode(dict(plan=sha(encode(doc)),card=c,schedule=sha(raw))):
            raise ValueError(f"helper {c} binding mismatch")
    export(root,dest,doc,json.loads(raw),raw)


if __name__=="__main__":
    if sys.argv[1]=="plan":
        plan(Path(sys.argv[2]),Path(sys.argv[3]),list(map(int,sys.argv[4:])))
    elif sys.argv[1]=="monitor":
        monitor(Path("/original"),Path("/parallel"))
