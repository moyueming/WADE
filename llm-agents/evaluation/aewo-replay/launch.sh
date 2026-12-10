#!/usr/bin/env bash
set -euo pipefail
b=/root/.cache/modelscope/wade
src=$(cd -- "$(dirname -- "$0")" && pwd)
img=$(docker inspect -f '{{.Image}}' wade-qwen35-9b-test)
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' collect-qwen35-9b)
[[ -n "$pilot" && -f "$pilot/tools/kreda_llm_pilot/run.py" ]] || { echo "Collector source unavailable"; exit 1; }
name=wade-real-step-npu5
trace="$b/training/galaxy-step.xoVoVP/trace.jsonl"
[[ -s "$trace" ]] || { echo "Missing original probe trace: $trace"; exit 1; }
if docker inspect "$name" >/dev/null 2>&1; then
  echo "Existing probe: $name. Not starting a duplicate."
  exit 1
fi
info=$(npu-smi info)
if ! awk '/Process id/{p=1} END{exit !p}' <<<"$info"; then
  echo "Cannot identify NPU process table. No job started."
  exit 1
fi
if awk '/Process id/{p=1} p && /^\|[[:space:]]*5[[:space:]]+[0-9]+[[:space:]]+[0-9]+[[:space:]]/{busy=1} END{exit !busy}' <<<"$info"; then
  echo "NPU 5 already has a process. No job started."
  exit 1
fi
out=$(mktemp -d "$b/training/galaxy-replay.XXXXXX")
printf 'Output: %s\n' "$out"
echo "$info" > "$out/npu-before.txt"
docker run -d --rm --pull=never --network none --name "$name" \
  --device=/dev/davinci5 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --mount "type=bind,src=$b/training/env-tf530-v1,dst=/trainenv,readonly" \
  --mount "type=bind,src=$b/models/Qwen3.5-9B,dst=/model,readonly" \
  --mount "type=bind,src=$trace,dst=/prior/trace.jsonl,readonly" \
  --mount "type=bind,src=$pilot,dst=/pilot,readonly" \
  --mount "type=bind,src=$src,dst=/job,readonly" \
  --mount "type=bind,src=$out,dst=/out" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e HF_HOME=/out/hf-cache \
  --entrypoint /bin/bash "$img" -c '
    exec > >(tee /out/run.log) 2>&1
    set -eu
    export PYTHONPATH="/pilot:/pilot/src${PYTHONPATH:+:$PYTHONPATH}"
    echo "Checking CANN on NPU 5 before loading model weights"
    /trainenv/bin/python -u -c "import torch, torch_npu, tbe
print(\"TBE_IMPORT_OK\", tbe.__file__)
x = torch.ones(1, 8, 16, dtype=torch.bfloat16, device=\"npu:0\")
w = torch.ones(8, 1, 4, dtype=x.dtype, device=x.device)
y = torch.nn.functional.conv1d(x, w, groups=8)
assert (y == 4).all().item(), \"unexpected convolution result\"
print(\"NPU_CONV_OK\")"
    echo "Replaying original Galaxy decision on NPU 5"
    /trainenv/bin/python -u /job/probe.py replay
    echo "Starting clean adapter reload"
    /trainenv/bin/python -u /job/probe.py reload'
printf 'Monitor: tail -F %q/run.log\n' "$out"
