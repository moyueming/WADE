#!/usr/bin/env bash
set -euo pipefail
b=/root/.cache/modelscope/wade
name=wade-9b-phase1-1000-npu5-v1
out="$b/training/full-9b-16plus16-1000-npu5-v1"
fb="$b/training/initial-fit-1000-v1/initial-feedback"
fit=wade-9b-initial-fit-1000-v1
if docker inspect "$name" >/dev/null 2>&1; then
  docker inspect -f 'Existing job: {{.State.Status}} exit={{.State.ExitCode}}' "$name"
  echo "docker logs --tail 30 -f $name"
  exit 0
fi
info=$(npu-smi info)
grep -Eq 'No running processes found in NPU 5([ |]|$)' <<<"$info" || { echo 'NPU 5 not confirmed idle; no job started'; exit 1; }
grep -Eq '^\|[[:space:]]*5[[:space:]]+910B4[[:space:]]*\|[[:space:]]*OK ' <<<"$info" || { echo 'NPU 5 health not confirmed'; exit 1; }
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' "$fit")
img=$(docker inspect -f '{{.Image}}' "$fit")
test -s "$pilot/tools/kreda_llm_pilot/run.py"
test -s "$fb/provenance.json"
test -s "$b/training/initial-collect-v1/complete.json"
test -s "$b/models/Qwen3.5-9B/config.json"
mkdir "$out"
docker run -d --pull=never --network none --name "$name" \
  --device=/dev/davinci5 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  --shm-size=2g --log-opt max-size=32m --log-opt max-file=3 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v "$b/training/env-tf530-v1:/trainenv:ro" -v "$b/models/Qwen3.5-9B:/model:ro" \
  -v "$b/datasets/data/galaxy:/galaxy:ro" -v "$pilot:/pilot:ro" -v "$PWD:/job:ro" \
  -v "$fb:/feedback:ro" -v "$out:/out" -v "$b/training/initial-collect-v1:/collection:ro" \
  -e GRPO_ARM=full -e GRPO_IMAGE="$img" -e KREDA_PHASE_ONE=1 -e WADE_EXECUTION=aewo \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 \
  --entrypoint /bin/bash "$img" /job/inside.sh
echo "Monitoring: docker logs --tail 30 -f $name"
echo "Output: $out"
