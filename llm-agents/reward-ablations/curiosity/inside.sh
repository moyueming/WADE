#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /out/run.log) 2>&1
start=$(date +%s)
echo "start $start npu=$KREDA_NPU" >> /out/phase-times.log
trap 'echo "end $(date +%s) elapsed_s=$(($(date +%s)-start)) exit=$?" >> /out/phase-times.log' EXIT
mkdir -p /tmp/kreda-runtime
cp -r /pilot/src/. /tmp/kreda-runtime/
mkdir -p /tmp/kreda-runtime/kreda/{envs,rl,scorer}
cp /job/{aewo,galaxy_store,galaxy_env,observation}.py /tmp/kreda-runtime/kreda/envs/
cp /job/{learning,features,io,schema,collection,data,environment,evidence}.py /tmp/kreda-runtime/kreda/rl/
cp /job/model.py /tmp/kreda-runtime/kreda/scorer/
export PYTHONPATH="/tmp/kreda-runtime:/pilot:/job${PYTHONPATH:+:$PYTHONPATH}"
p=/trainenv/bin/python
"$p" -u -c 'import torch,torch_npu,tbe; assert torch.npu.device_count()==1; x=torch.ones(1,1,3,device="npu:0"); assert torch.nn.functional.conv1d(x,x).item()==3; print("NPU_CONV_OK")'
"$p" -u /job/preflight.py
"$p" -u /job/runner.py
