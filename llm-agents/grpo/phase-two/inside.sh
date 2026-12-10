#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /out/run.log) 2>&1
mkdir -p /tmp/wade-src
cp -r /pilot/src/. /tmp/wade-src/
mkdir -p /tmp/wade-src/kreda/{envs,rl,scorer}
cp /job/{aewo,galaxy_store,galaxy_env,observation}.py /tmp/wade-src/kreda/envs/
cp /job/{learning,features,io,schema,collection,data,environment,evidence}.py /tmp/wade-src/kreda/rl/
cp /job/model.py /tmp/wade-src/kreda/scorer/
export PYTHONPATH="/tmp/wade-src:/pilot:/job:/delivery${PYTHONPATH:+:$PYTHONPATH}"
p=/trainenv/bin/python
case "$1" in
  fit) exec "$p" -u /delivery/fit.py ;;
  train)
    "$p" -c 'import torch,torch_npu,tbe; assert torch.npu.device_count()==1; x=torch.ones(1,1,3,device="npu:0"); assert torch.nn.functional.conv1d(x,x).item()==3'
    exec "$p" -u /delivery/runner.py ;;
  *) exit 2 ;;
esac
