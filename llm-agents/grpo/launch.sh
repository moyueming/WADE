#!/usr/bin/env bash
set -euo pipefail
b=/root/.cache/modelscope/wade
src=$(cd -- "$(dirname -- "$0")" && pwd)
arm=${GRPO_ARM:-execution}
args=()
case "$arm" in
  execution) card=5 ;;
  full)
    card=6
    f="$b/training/llm-feedback-v1"
    for p in provenance.json reward/files.json potential/files.json; do
      [[ -s "$f/$p" ]] || { echo "Missing fitted 9B training feedback: $f/$p. NOT started."; exit 1; }
    done
    args+=(--mount "type=bind,src=$f,dst=/feedback,readonly")
    ;;
  *) echo "GRPO_ARM must be execution or full"; exit 1 ;;
esac
img=$(docker inspect -f '{{.Image}}' wade-qwen35-9b-test)
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' collect-qwen35-9b)
test -s "$pilot/tools/kreda_llm_pilot/run.py"
test -s "$b/models/Qwen3.5-9B/config.json"
out="$b/training/grpo-$arm-v1"
name="kreda-grpo-$arm-v1"
if [[ -s "$out/result.json" ]]; then echo "Already completed: $out/result.json"; exit 0; fi
if docker inspect "$name" >/dev/null 2>&1; then echo "Already present: $name"; exit 1; fi
info=$(npu-smi info)
awk '/Process id/{p=1} END{exit !p}' <<<"$info" || { echo "Cannot check NPU processes"; exit 1; }
if awk -v n="$card" '/Process id/{p=1} p && $1=="|" && $2==n && $3~/^[0-9]+$/ && $4~/^[0-9]+$/{busy=1} END{exit !busy}' <<<"$info"; then echo "NPU $card busy; stopped"; exit 1; fi
mkdir -p "$out"
docker run -d --rm --pull=never --network none --name "$name" "${args[@]}" \
  --device="/dev/davinci$card" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --mount "type=bind,src=$b/training/env-tf530-v1,dst=/trainenv,readonly" \
  --mount "type=bind,src=$b/models/Qwen3.5-9B,dst=/model,readonly" \
  --mount "type=bind,src=$b/datasets/data/galaxy,dst=/galaxy,readonly" \
  --mount "type=bind,src=$pilot,dst=/pilot,readonly" --mount "type=bind,src=$src,dst=/job,readonly" \
  --mount "type=bind,src=$out,dst=/out" -e GRPO_ARM="$arm" -e GRPO_IMAGE="$img" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e HF_HOME=/out/hf-cache --entrypoint /bin/bash "$img" -ec '
    exec > >(tee -a /out/run.log) 2>&1
    export PYTHONPATH="/pilot:/pilot/src${PYTHONPATH:+:$PYTHONPATH}"
    begin=$(date +%s)
    echo "start $begin" >> /out/phase-times.log
    rc=0
    /trainenv/bin/python -u /job/runner.py || rc=$?
    echo "end $(date +%s) elapsed_s=$(($(date +%s)-begin)) exit=$rc" >> /out/phase-times.log
    exit "$rc"'
printf 'Monitor: tail -n 30 -F %s/run.log\n' "$out"
