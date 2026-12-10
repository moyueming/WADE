(
set -euo pipefail
B=/root/.cache/modelscope/wade
T="$B/training/grpo-execution-v1"
A="$B/training/9b-execution-final-09b6s3t9/9b-execution-final.tar.gz"
M=qwen35-9b-grpo-execution-final
S="serve-$M-merged"
C="collect-$M-merged"
O="$B/decision20-sample-v1/$M-merged-v2"
EP=http://127.0.0.1:8105/v1/chat/completions
IMG=$(docker inspect -f '{{.Image}}' wade-qwen35-9b-test)
P=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' collect-qwen35-9b)
test -s "$P/tools/kreda_llm_pilot/batch.py"
printf '%s  %s\n' 345befe1cbe9d40c34db0d6b329e69a8cf89ab7c4b2d68d1e27f5f2a4292a879 "$A" \
  31a0c8fb646d1a95e1c55eec8aba9343687901eea115e982525598013642105d "$T/adapter/adapter_model.safetensors" | sha256sum -c -
python3 - "$A" "$T" "$IMG" "$B" "$P" <<'PY'
import json, hashlib, sys, tarfile
from pathlib import Path
a,t,img,b,p=sys.argv[1:]
t,b,p=map(Path,(t,b,p))
with tarfile.open(a) as f:
    for name in ("setup.json","result.json","adapter/adapter_config.json","adapter/adapter_model.safetensors"):
        if f.extractfile(name).read()!=(t/name).read_bytes(): raise SystemExit("Archive mismatch: "+name)
r=json.loads((t/"result.json").read_bytes())
cfg=json.loads((t/"setup.json").read_bytes())
if (r["status"],r["arm"],r["groups"],r["updates"],r["decisions"],r["sessions"],cfg["image"])!=("completed","execution",32,568,2560,128,img):
    raise SystemExit("Training result or image mismatch")
for path,expected in [(b/"datasets/data/galaxy/galaxies.csv",cfg["csv"]),
                      (p/"tools/kreda_llm_pilot/run.py",cfg["files"]["/pilot/tools/kreda_llm_pilot/run.py"]),
                      *((b/"models/Qwen3.5-9B"/n,cfg["files"]["/model/"+n]) for n in ("config.json","tokenizer.json"))]:
    h=hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda:src.read(1<<20),b""): h.update(chunk)
    if h.hexdigest()!=expected: raise SystemExit("Input mismatch: "+str(path))
PY
for n in "$C" "$S"; do
  if docker inspect "$n" >/dev/null 2>&1; then echo "STOP: existing $n; inspect its logs."; exit 1; fi
done
info=$(npu-smi info)
grep -qi 'Process id' <<<"$info" || { echo "STOP: cannot verify NPU processes"; exit 1; }
if awk '/Process id/{p=1} p && $1=="|" && $2==5 && $3~/^[0-9]+$/ && $4~/^[0-9]+$/{busy=1} END{exit !busy}' <<<"$info"; then echo "STOP: NPU 5 busy"; exit 1; fi
mkdir -p "$(dirname "$O")"
mkdir "$O" || { echo "STOP: existing output left untouched"; exit 1; }
sha256sum "$A" "$T/adapter/"{adapter_model.safetensors,adapter_config.json} "$P/tools/kreda_llm_pilot/"{run,batch}.py > "$O/inputs.sha256"
D="$O/merged-model"
mkdir "$D"
docker run --rm --network none --pull=never --cpus=4 --memory=44g   -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro   -v "$B/training/env-tf530-v1:/trainenv:ro" -v "$B/models/Qwen3.5-9B:/model:ro"   -v "$T/adapter:/adapter:ro" -v "$PWD:/job:ro" -v "$D:/merged"   -e HF_HUB_OFFLINE=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=4   --entrypoint /bin/bash "$IMG" -ec '
    driver=/usr/local/Ascend/driver
    hal=$(find -L "$driver" -name libascend_hal.so -type f ! -ipath "*/stub*/*" -print -quit)
    test -n "$hal" || { echo "STOP: libascend_hal.so absent from mounted driver"; exit 1; }
    export LD_LIBRARY_PATH="$(dirname "$hal"):$driver/lib64/common:$driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec /trainenv/bin/python -u /job/merge_final.py' 2>&1 | tee "$O/merge.log"
test -s "$D/merge-receipt.json"
docker run -d --name "$S" --pull=never --shm-size=2g \
  --device=/dev/davinci5 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$D:/model:ro" \
  -e HF_HUB_OFFLINE=1 -p 127.0.0.1:8105:8000 \
  --log-opt max-size=20m --log-opt max-file=2 --entrypoint /bin/bash "$IMG" -lc \
    'exec vllm serve /model --served-model-name "$1" --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.85 --enforce-eager' bash "$M"
ready=0
for i in $(seq 1 120); do
  [[ "$(docker inspect -f '{{.State.Running}}' "$S")" == true ]] || break
  if curl --noproxy '*' -fsS --max-time 4 "${EP%/chat/completions}/models" 2>/dev/null > "$O/models.json" &&
    python3 -c 'import json,sys;sys.exit(not any(x["id"]==sys.argv[1] and x.get("root")=="/model" for x in json.load(sys.stdin)["data"]))' "$M" < "$O/models.json"; then ready=1; break; fi
  sleep 5
done
[[ "$ready" == 1 ]] || { echo "ADAPTER_NOT_READY: no collection"; docker logs --tail 40 "$S"; exit 1; }
python3 - "$EP" "$M" "$O" <<'PY'
import json,sys
from urllib.request import Request,ProxyHandler,build_opener
from pathlib import Path
url,model,out=sys.argv[1:]
body=dict(model=model,messages=[dict(role="user",content="Reply with 5.")],temperature=0,max_tokens=8,chat_template_kwargs=dict(enable_thinking=False))
with build_opener(ProxyHandler({})).open(Request(url,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=180) as resp:
    data=json.load(resp)
if data.get("model")!=model or not data.get("choices"): raise SystemExit("Adapter inference failed")
Path(out,"adapter-probe.json").write_text(json.dumps(data))
print("ADAPTER_SERVICE_OK",model)
PY
cat > "$O/verify.py" <<'PY'
import hashlib,json,os
from pathlib import Path
d=Path("/out")
files={}
for i in range(1,51):
    p=d/f"trace-{i:03}.jsonl"
    raw=p.read_bytes()
    rows=[json.loads(x) for x in raw.splitlines()]
    seed=31000+i
    m=os.environ["BATCH_MODEL"]
    if len(rows)!=22 or (rows[0]["kind"],rows[0]["seed"],rows[0]["model"],rows[0]["protocol"])!=("start",seed,m,"decision20-sample-v1") or (rows[-1]["kind"],rows[-1]["decisions"])!=("end",20):
        raise ValueError(f"bad trace: {i}")
    for j,r in enumerate(rows[1:-1],1):
        q=r["request"]
        if (r["kind"],r["step"],q["seed"],q["model"],q["temperature"],q["max_tokens"],q["top_k"],q["top_p"])!=("step",j,seed*100+j,m,.7,64,-1,1):
            raise ValueError(f"bad decision: {i}/{j}")
    files[p.name]=hashlib.sha256(raw).hexdigest()
(d/"final50.json").write_text(json.dumps(dict(model=m,sessions=50,decisions=1000,files=files),indent=2))
print("FINAL50_OK sessions=50 decisions=1000")
PY
docker run -d --pull=never --network host --name "$C" --log-opt max-size=10m --log-opt max-file=2 \
  -v "$P:/pilot:ro" -v "$B/datasets/data/galaxy:/galaxy:ro" -v "$O:/out" \
  -e PYTHONDONTWRITEBYTECODE=1 -e BATCH_MODEL="$M" -e BATCH_ENDPOINT="$EP" \
  --entrypoint /bin/bash "$IMG" -ec '
    exec > >(tee -a /out/run.log) 2>&1
    export PYTHONPATH="/pilot:/pilot/src${PYTHONPATH:+:$PYTHONPATH}"
    /usr/local/python3.11.14/bin/python3 -m venv --system-site-packages /tmp/collect-env
    p=/tmp/collect-env/bin/python
    "$p" -m pip install --disable-pip-version-check gymnasium==1.4.0 pandas==2.3.3
    "$p" -m pip freeze > /out/environment.txt
    "$p" -u /pilot/tools/kreda_llm_pilot/batch.py
    exec "$p" /out/verify.py'
echo "Progress: docker logs -f --tail 10 $C"
)
