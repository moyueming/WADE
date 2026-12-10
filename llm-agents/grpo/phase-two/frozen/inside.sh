#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /out/run.log) 2>&1
trap 'echo "JOB_EXIT status=$? utc=$(date -u +%FT%TZ)"' EXIT
echo "JOB_START utc=$(date -u +%FT%TZ)"
mkdir -p /tmp/kreda-runtime
cp -r /pilot/src/. /tmp/kreda-runtime/
mkdir -p /tmp/kreda-runtime/kreda/{envs,rl,scorer}
cp /job/{aewo,galaxy_store,galaxy_env,observation}.py /tmp/kreda-runtime/kreda/envs/
cp /job/{learning,features,io,schema,collection,data,environment,evidence}.py /tmp/kreda-runtime/kreda/rl/
cp /job/model.py /tmp/kreda-runtime/kreda/scorer/
export PYTHONPATH="/tmp/kreda-runtime:/pilot:/job${PYTHONPATH:+:$PYTHONPATH}"
p=/trainenv/bin/python
"$p" -u - <<'PY'
import gzip,json
from pathlib import Path
import torch,torch_npu,tbe
from boundary import initial,need
from feedback import provenance
from kreda.rl.io import file_hash
root=Path("/collection")
pair=root/"pair-000.json.gz"
need(file_hash(pair)=="ffd227d2eb10d2ae407927e9df232b73bd740e2b3b10f313b99b8048341953c0","wrong source")
with gzip.open(pair,"rt") as f:
    ref=json.load(f)
initial(provenance(Path("/feedback")))
need(ref["dataset_sha256"]==file_hash("/galaxy/galaxies.csv") and
     ref["model_config_sha256"]==file_hash("/model/config.json"),"wrong dataset or model")
import os
need(ref["serving_image"]==os.environ["GRPO_IMAGE"],"wrong image")
need(torch.npu.device_count()==1,"require one NPU")
x=torch.ones(1,1,3,device="npu:0")
need(torch.nn.functional.conv1d(x,x).item()==3,"NPU/CANN not ready")
print("FORMAL_INPUT_OK cpu_scorers=initial-1000 npu=5",flush=True)
PY
rd=/out/rehearsal
if [[ ! -s "$rd/device-ok.json" ]]; then
  mkdir -p "$rd"
  w=$(mktemp -d "$rd/device.XXXXXX")
  "$p" -u /job/rehearse.py npu:0 "$rd"
  "$p" -u /job/device_check.py "$w"
  cp "$w/device-ok.json" "$rd/device-ok.json"
fi
echo "FORMAL_PROCESS_START utc=$(date -u +%FT%TZ)"
"$p" -u /job/runner.py
