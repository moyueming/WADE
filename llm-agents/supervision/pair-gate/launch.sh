#!/usr/bin/env bash
set -euo pipefail
ref=kreda-feedback-pair-rehearsal
svc=wade-qwen35-9b-test
name=kreda-9b-pair-gate-v1
b=/root/.cache/modelscope/wade
out=$b/training/pair-gate-v1
if docker inspect "$name" >/dev/null 2>&1; then
  echo "Container already exists; inspect its logs instead of restarting: $name"
  exit 0
fi
mountsrc() { docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$2\"}}{{.Source}}{{end}}{{end}}" "$1"; }
refs=$(mountsrc "$ref" /out)
pilot=$(mountsrc "$ref" /pilot)
env=$(mountsrc "$ref" /trainenv)
model=$(mountsrc "$svc" /model)
[[ "$(realpath -e "$model")" == "$(realpath -e "$b/models/Qwen3.5-9B")" ]]
[[ "$(docker inspect -f '{{.State.Running}}' "$svc")" == true ]]
docker port "$svc" 8000/tcp | grep -Fxq '127.0.0.1:8103'
test -s "$refs/pair-1.json"
test -s "$pilot/tools/kreda_llm_pilot/run.py"
mkdir "$out"
docker run -d --name "$name" --pull=never --network host \
  -v "$PWD:/job:ro" -v "$refs:/refs:ro" -v "$out:/result" \
  -v "$pilot:/pilot:ro" -v "$env:/trainenv:ro" -v "$b/datasets/data/galaxy:/galaxy:ro" \
  -e SERVING_IMAGE="$(docker inspect -f '{{.Image}}' "$svc")" \
  -e SERVING_ID="$(docker inspect -f '{{.Id}}' "$svc")" \
  -e MODEL_CONFIG_HASH="$(sha256sum "$model/config.json" | cut -d ' ' -f1)" \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint /bin/bash "$(docker inspect -f '{{.Image}}' "$ref")" -ec '
    set -o pipefail
    cp -r /pilot/src /tmp/gate-src
    cp /job/{aewo,galaxy_env,galaxy_store,observation}.py /tmp/gate-src/kreda/envs/
    cp /job/{environment,evidence}.py /tmp/gate-src/kreda/rl/
    export PYTHONPATH="/tmp/gate-src:/pilot:/job${PYTHONPATH:+:$PYTHONPATH}"
    /trainenv/bin/python -u /job/gate.py 2>&1 | tee /result/run.log'
echo "Output: $out"
