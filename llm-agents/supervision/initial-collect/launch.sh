#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
gate=kreda-9b-pair-gate-v1
svc=wade-qwen35-9b-test
name=kreda-9b-initial-collect-1000-v1
b=/root/.cache/modelscope/wade/training
out="$b/initial-collect-1000-v1"
pilot="${WADE_INITIAL_PILOT-$b/initial-collect-v1}"
mounts=()
if [[ -n "$pilot" && ( -e "$pilot" || -n "${WADE_INITIAL_PILOT:-}" ) ]]; then
  test -s "$pilot/complete.json" || { echo "Incomplete pilot: $pilot" >&2; exit 1; }
  mounts+=(-v "$pilot:/pilot-batch:ro")
fi
if docker inspect "$name" >/dev/null 2>&1; then
  docker inspect -f 'Existing collector: {{.State.Status}} exit={{.State.ExitCode}}' "$name"
  exit 0
fi
[[ "$(docker inspect -f '{{.State.Running}}' "$svc")" == true ]]
docker port "$svc" 8000/tcp | grep -Fxq '127.0.0.1:8103'
model=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/model"}}{{.Source}}{{end}}{{end}}' "$svc")
mkdir -p "$out"
docker run -d --pull=never --name "$name" --network host --volumes-from "$gate:ro" \
  -v "$PWD:/collector:ro" -v "$out:/batch" "${mounts[@]}" \
  --mount "type=bind,src=$PWD/../refresh-collect/prepare.py,dst=/sampling/initial_prepare.py,readonly" \
  -e WADE_INITIAL_CANARY_SHA256 \
  -e SERVING_ID="$(docker inspect -f '{{.Id}}' "$svc")" \
  -e SERVING_IMAGE="$(docker inspect -f '{{.Image}}' "$svc")" \
  -e MODEL_CONFIG_HASH="$(sha256sum "$model/config.json" | cut -d ' ' -f1)" \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint /bin/bash "$(docker inspect -f '{{.Image}}' "$gate")" -ec '
    set -o pipefail
    mkdir -p /tmp/gate-src
    cp -r /pilot/src/. /tmp/gate-src/
    cp /job/{aewo,galaxy_env,galaxy_store,observation}.py /tmp/gate-src/kreda/envs/
    cp /job/{environment,evidence}.py /tmp/gate-src/kreda/rl/
    export PYTHONPATH="/tmp/gate-src:/pilot:/job:/sampling${PYTHONPATH:+:$PYTHONPATH}"
    /trainenv/bin/python -u /collector/initial_batch.py 2>&1 | tee -a /batch/run.log'
echo "Output: $out"
