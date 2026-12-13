#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sha256sum --quiet -c files.sha256
b=/root/.cache/modelscope/wade
t="$b/training"
phase="$t/full-9b-16plus16-1000-npu5-v1"
fit="$t/refresh-016-session-fit-v1"
anchor=wade-9b-phase1-1000-npu5-v1
img=$(docker inspect -f '{{.Image}}' "$anchor")
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' "$anchor")
[[ -d "$pilot/src" && -s "$phase/refresh-required.json" ]]
store=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"]["/job/galaxy_store.py"])' "$phase/setup.json")
case "$store" in
  "$(sha256sum frozen/galaxy_store.py | cut -d' ' -f1)") job="$PWD/frozen" ;;
  "$(sha256sum ../phase-one/galaxy_store.py | cut -d' ' -f1)") job="$(realpath ../phase-one)" ;;
  *) echo 'Unknown phase-one Galaxy loader' >&2; exit 1 ;;
esac
common=(--pull=never --network none -v "$PWD:/delivery:ro" -v "$job:/job:ro"
  -v "$pilot:/pilot:ro" -v "$t/env-tf530-v1:/trainenv:ro" -v "$phase:/phase:ro"
  -e GRPO_IMAGE="$img" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e HF_HUB_OFFLINE=1)
case "${1:-}" in
  fit)
    name=wade-refresh-016-session-fit-v1
    out=$fit
    archive="$t/refresh-016-parallel-v1/refresh-016-1000-v1.tar"
    if [[ "$job" != "$PWD/frozen" ]]; then
      archive="$t/published-feedback/refresh-016-1000-v1.tar"
      python3 midpoint.py --assemble-only --archive "$archive"
    fi
    [[ -s "$archive" ]]
    args=(--cpus=2 -v "$archive:/inputs/pairs.tar:ro" -e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
    ;;
  train)
    name=wade-9b-phase2-1000-npu5-v1
    out="$t/full-9b-phase2-1000-npu5-v1"
    [[ "$(docker inspect -f '{{.State.Status}}:{{.State.ExitCode}}' wade-refresh-016-session-fit-v1)" == exited:0 ]]
    [[ -s "$fit/refreshed-feedback/provenance.json" ]]
    args=(--shm-size=2g --device=/dev/davinci5 --device=/dev/davinci_manager
      --device=/dev/devmm_svm --device=/dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
      -v "$b/models/Qwen3.5-9B:/model:ro" -v "$b/datasets/data/galaxy:/galaxy:ro"
      -v "$fit/refreshed-feedback:/feedback:ro" -e GRPO_ARM=full -e WADE_EXECUTION=aewo -e KREDA_PHASE_TWO=1)
    ;;
  *) echo 'usage: bash launch.sh fit|train'; exit 2 ;;
esac
if docker container inspect "$name" >/dev/null 2>&1; then
  status=$(docker inspect -f '{{.State.Status}}:{{.State.ExitCode}}' "$name")
  case "$status" in
    running:*|exited:0) echo "$name $status"; exit 0 ;;
    *) echo "$name $status; inspect docker logs before restarting"; exit 1 ;;
  esac
fi
if [[ "$1" == train ]]; then
  info=$(npu-smi info)
  grep -Eq 'No running processes found in NPU 5([ |]|$)' <<<"$info" || { echo 'NPU 5 not confirmed idle'; exit 1; }
  grep -Eq '^\|[[:space:]]*5[[:space:]]+910B4[[:space:]]*\|[[:space:]]*OK ' <<<"$info" || { echo 'NPU 5 health not confirmed'; exit 1; }
fi
mkdir -p "$out"
docker run -d --name "$name" "${common[@]}" "${args[@]}" -v "$out:/out" \
  --entrypoint /bin/bash "$img" /delivery/inside.sh "$1"
echo "Progress: docker logs -f --tail 20 $name"
