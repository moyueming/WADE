#!/usr/bin/env bash
set -euo pipefail
job=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$job/../../.." && pwd)
py=${PYTHON:-python}
if [[ $# == 1 && $1 == --check-only ]]; then
  exec "$py" "$job/merge_final.py" --check-only
elif [[ $# != 0 ]]; then
  echo "Usage: bash $0 [--check-only]" >&2
  exit 2
fi

base=${WADE_BASE_MODEL:-/model}
csv=${WADE_GALAXY_CSV:-"$root/llm-agents/data/galaxy/galaxies.csv"}
out=${WADE_OUT:-"$root/outputs/wade-final50"}
image=${WADE_IMAGE:?Set WADE_IMAGE to a local vLLM Ascend image for Qwen3.5-9B}
card=${WADE_NPU:-5}
endpoint=http://127.0.0.1:8105/v1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/llm-agents:$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
model=$("$py" "$job/evaluate_wade.py" --model-name)

[[ $card =~ ^[0-9]+$ && -c /dev/davinci$card ]] || { echo 'Invalid Ascend device' >&2; exit 1; }
info=$(npu-smi info)
grep -qi 'Process id' <<<"$info" || { echo 'Cannot verify NPU processes' >&2; exit 1; }
if awk -v card="$card" '/Process id/{p=1} p && $1=="|" && $2==card && $3~/^[0-9]+$/ && $4~/^[0-9]+$/{busy=1} END{exit !busy}' <<<"$info"; then
  echo "NPU $card busy" >&2; exit 1
fi
image_id=$(docker image inspect -f '{{.Id}}' "$image")
printf '%s  %s\n' 4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072 "$csv" | sha256sum -c -
mkdir -p "$(dirname -- "$out")"
mkdir "$out" || { echo 'Choose a new WADE_OUT directory' >&2; exit 1; }
out=$(cd -- "$out" && pwd)
printf '%s\n' "$image_id" > "$out/image.txt"
sha256sum "$job/"{launch.sh,base.sha256,merge_final.py,evaluate_wade.py} \
  "$root/llm-agents/tools/kreda_llm_pilot/"{run,batch}.py \
  "$root/llm-agents/configs/kreda/galaxy.yaml" "$csv" > "$out/inputs.sha256"
"$py" -u "$job/merge_final.py" --base "$base" --out "$out/merged-model" 2>&1 | tee "$out/merge.log"
test -s "$out/merged-model/merge-receipt.json"

server=$(docker run -d --rm --pull=never --shm-size=2g \
  --device="/dev/davinci$card" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$out/merged-model:/model:ro" \
  -e HF_HUB_OFFLINE=1 -p 127.0.0.1:8105:8000 \
  --log-opt max-size=20m --log-opt max-file=2 --entrypoint /bin/bash "$image_id" -lc \
  'exec vllm serve /model --served-model-name "$1" --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.85 --enforce-eager' bash "$model")
trap 'docker stop "$server" >/dev/null 2>&1 || true' EXIT
ready=0
for i in $(seq 1 120); do
  [[ $(docker inspect -f '{{.State.Running}}' "$server") == true ]] || break
  if curl --noproxy '*' -fsS --max-time 4 "$endpoint/models" 2>/dev/null > "$out/models.json" &&
    "$py" -c 'import json,sys;sys.exit(not any(x["id"]==sys.argv[1] and x.get("root")=="/model" for x in json.load(sys.stdin)["data"]))' "$model" < "$out/models.json"; then
    ready=1; break
  fi
  sleep 5
done
if [[ $ready != 1 ]]; then
  echo 'WADE service did not become ready' >&2
  docker logs --tail 40 "$server" >&2
  exit 1
fi
"$py" -u "$job/evaluate_wade.py" "$csv" "$out" "$endpoint/chat/completions" 2>&1 | tee "$out/run.log"
echo "Results: $out/final50.json"
