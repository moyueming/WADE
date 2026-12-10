#!/usr/bin/env bash
set -euo pipefail
b=/root/.cache/modelscope/wade
arm=${1:-curiosity}
case "$arm" in
  curiosity) card=${KREDA_NPU:-5} ;;
  atena-style) card=7 ;;
  *) echo "Unknown arm: $arm"; exit 1 ;;
esac
n=kreda-grpo-$arm-16plus16-v1
d="$b/training/grpo-$arm-16plus16-v1"
[[ "$card" =~ ^[0-7]$ ]] || { echo 'KREDA_NPU must be 0..7'; exit 1; }
if [[ -s "$d/result.json" ]]; then echo "Already completed: $d/result.json"; exit 0; fi
if docker inspect "$n" >/dev/null 2>&1; then echo "Existing container: $n; inspect logs, not starting another"; exit 0; fi
info=$(npu-smi info)
if [[ "$arm" == atena-style ]]; then
  ids=$(docker ps -q)
  for id in $ids; do
    devices=$(docker inspect -f '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' "$id")
    if grep -Fxq /dev/davinci7 <<<"$devices"; then
      echo "STOP: running container $(docker inspect -f '{{.Name}}' "$id") has NPU 7; no service stopped"
      exit 1
    fi
  done
fi
grep -Eq "No running processes found in NPU $card([ |]|$)" <<<"$info" &&
grep -Eq "^\|[[:space:]]+$card[[:space:]]+910B4[[:space:]]+\|[[:space:]]+OK[[:space:]]" <<<"$info" ||
  { echo "STOP: NPU $card not confirmed healthy and idle. No service stopped."; exit 1; }
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' collect-qwen35-9b)
img=$(docker inspect -f '{{.Image}}' wade-qwen35-9b-test)
test -s "$pilot/tools/kreda_llm_pilot/run.py"
ref="$b/training/grpo-execution-v1"
test -s "$ref/result.json" && test -d "$ref/attempts" || { echo "Missing original training runs: $ref"; exit 1; }
mkdir -p "$d"
docker run -d --rm --pull=never --network none --name "$n" \
  --device="/dev/davinci$card" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  --shm-size=2g --log-opt max-size=32m --log-opt max-file=3 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --mount "type=bind,src=$b/training/env-tf530-v1,dst=/trainenv,readonly" \
  --mount "type=bind,src=$b/models/Qwen3.5-9B,dst=/model,readonly" \
  --mount "type=bind,src=$b/datasets/data/galaxy,dst=/galaxy,readonly" \
  --mount "type=bind,src=$pilot,dst=/pilot,readonly" --mount "type=bind,src=$PWD,dst=/job,readonly" \
  --mount "type=bind,src=$ref,dst=/reference,readonly" --mount "type=bind,src=$d,dst=/out" \
  -e GRPO_ARM="$arm" -e GRPO_IMAGE="$img" -e WADE_EXECUTION=aewo -e KREDA_NPU="$card" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 \
  --entrypoint /bin/bash "$img" /job/inside.sh
echo "Monitor: tail -n 25 -F $d/run.log"
