#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /out/run.log) 2>&1
m=wade-qwen35-9b-group016
mkdir -p /tmp/refresh-src
cp -r /pilot/src/. /tmp/refresh-src/
cp /job/{aewo,galaxy_env,galaxy_store,observation}.py /tmp/refresh-src/kreda/envs/
cp /job/{environment,evidence}.py /tmp/refresh-src/kreda/rl/
vllm serve /model --served-model-name "$m" --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.85 \
  --enforce-eager > /out/engine.log 2>&1 &
engine=$!
trap 'kill "$engine" 2>/dev/null || true' EXIT
ready=0
for i in $(seq 1 120); do
  kill -0 "$engine" 2>/dev/null || break
  if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then ready=1; break; fi
  sleep 5
done
if [[ "$ready" != 1 ]]; then tail -60 /out/engine.log; exit 1; fi
PYTHONPATH="/tmp/refresh-src:/pilot:/job${PYTHONPATH:+:$PYTHONPATH}" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  /trainenv/bin/python -u "${WADE_REFRESH_RUNNER:-/job/refresh.py}"
