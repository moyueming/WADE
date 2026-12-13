#!/usr/bin/env bash
set -euo pipefail
b=/root/.cache/modelscope/wade
t="$b/training/full-9b-16plus16-1000-npu5-v1"
out="$b/training/refresh-016-1000-v1"
c=wade-refresh-016-1000-npu5-v1
phase=wade-9b-phase1-1000-npu5-v1
if docker inspect "$c" >/dev/null 2>&1; then
  docker inspect -f 'Existing refresh: {{.State.Status}} exit={{.State.ExitCode}}' "$c"
  echo "docker logs -f --tail 20 $c"
  exit 0
fi
idle() {
  local info
  info=$(npu-smi info)
  grep -Eq 'No running processes found in NPU 5([ |]|$)' <<<"$info" &&
    grep -Eq '^\|[[:space:]]*5[[:space:]]+910B4[[:space:]]*\|[[:space:]]*OK ' <<<"$info" ||
    { echo 'STOP: NPU 5 not confirmed idle and healthy'; exit 1; }
}
idle
img=$(docker inspect -f '{{.Image}}' "$phase")
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' "$phase")
test -s "$pilot/tools/kreda_llm_pilot/run.py"
PYTHONPATH="$PWD" python3 - "$t" "$b" "$img" "$pilot" <<'PY'
import hashlib,json,sys
from pathlib import Path
from refresh import source
t,b,img,pilot=sys.argv[1:]
t,b,pilot=map(Path,(t,b,pilot))
setup=json.loads((t/"setup.json").read_bytes())
r=json.loads((t/"refresh-required.json").read_bytes())
CHECKPOINT,ADAPTER,CONFIG=source(setup,r)
meta=json.loads((t/"progress.json").read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
sig=hashlib.sha256(json.dumps(setup,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
if (r["protocol"],r["groups"],r["status"],r["updates"],meta["groups"],meta["decisions"],setup["image"],setup["arm"])!=(sig,16,"awaiting_refresh",320,16,1280,img,"full"):
    raise SystemExit("STOP: wrong phase-1 run")
for n,k,h in [("group-016.resume.pt","checkpoint_sha256",CHECKPOINT),("dev-adapter-016/adapter_model.safetensors","adapter_sha256",ADAPTER),("dev-adapter-016/adapter_config.json","adapter_config_sha256",CONFIG)]:
    if sha(t/n)!=h or r[k]!=h: raise SystemExit("STOP: "+n)
for n in ("config.json","tokenizer.json"):
    if sha(b/"models/Qwen3.5-9B"/n)!=setup["files"]["/model/"+n]: raise SystemExit("STOP: "+n)
if sha(pilot/"tools/kreda_llm_pilot/run.py")!=setup["files"]["/pilot/tools/kreda_llm_pilot/run.py"]: raise SystemExit("STOP: pilot changed")
print("GROUP016_SOURCE_OK")
PY
mkdir "$out"
mkdir "$out/merged"
docker run --rm --network none --pull=never --cpus=4 --memory=44g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v "$b/training/env-tf530-v1:/trainenv:ro" -v "$b/models/Qwen3.5-9B:/model:ro" \
  -v "$t/dev-adapter-016:/adapter:ro" -v "$PWD:/job:ro" -v "$out/merged:/merged" \
  -v "$t/refresh-required.json:/seal.json:ro" \
  -e HF_HUB_OFFLINE=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=4 \
  --entrypoint /bin/bash "$img" -ec '
    driver=/usr/local/Ascend/driver
    hal=$(find -L "$driver" -name libascend_hal.so -type f ! -ipath "*/stub*/*" -print -quit)
    test -n "$hal"
    export LD_LIBRARY_PATH="$(dirname "$hal"):$driver/lib64/common:$driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    cd /job
    /trainenv/bin/python -uc "import json; from merge_final import main; main(json.load(open(\"/seal.json\"))[\"adapter_sha256\"])"' 2>&1 | tee "$out/merge.log"
idle
mkdir "$out/batch"
docker run -d --pull=never --network none --name "$c" --shm-size=2g \
  --device=/dev/davinci5 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v "$out/merged:/model:ro" -v "$t:/phase:ro" -v "$b/training/env-tf530-v1:/trainenv:ro" \
  -v "$pilot:/pilot:ro" -v "$b/datasets/data/galaxy:/galaxy:ro" -v "$PWD:/job:ro" -v "$out/batch:/out" \
  -e IMAGE_ID="$img" -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint /bin/bash "$img" /job/inside.sh
echo "Progress: docker logs -f --tail 20 $c"
