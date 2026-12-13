#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
b=/root/.cache/modelscope/wade/training
name=wade-9b-initial-fit-1000-v1
out="$b/initial-fit-1000-v1"
gate=kreda-9b-initial-collect-v1
labels=/root/xyz/wade/initial-labels-1000-v1.json
archive=
mode=--expanded
if [[ $# == 2 && $1 == --collected ]]; then
  mode=--collected
  name=wade-9b-initial-fit-1000-recollected-v1
  out="$b/initial-fit-1000-recollected-v1"
  gate=kreda-9b-initial-collect-1000-v1
  labels=$2
  archive="$b/initial-collect-1000-v1/initial-1000-v1.tar"
  [[ "$labels" = /* && -s "$labels" && -s "$archive" ]] || {
    echo "Expected $archive and an absolute path to its expert labels" >&2; exit 1;
  }
elif [[ $# != 0 ]]; then
  echo "Usage: $0 [--collected /absolute/path/to/labels.json]" >&2
  exit 2
fi
if docker container inspect "$name" >/dev/null 2>&1; then
  docker inspect -f 'Existing fit: {{.State.Status}} exit={{.State.ExitCode}}' "$name"
  exit 0
fi
if [[ $mode == --expanded ]]; then
  for p in "$b"/export-1000.*/initial-1000-v1.tar; do
    [[ -f "$p" ]] || continue
    if [[ "$(sha256sum "$p" | cut -d' ' -f1)" == 0eb042c279c17ad38537f81183bc57164e90643b62819174d23db9a0f7e2cef8 ]]; then
      archive=$p
      break
    fi
  done
  [[ -n "$archive" ]] || { echo 'Missing verified initial archive'; exit 1; }
  echo "197c47dcb9af193fc2ff8c93bd0bc08fd2143d469e9d2d8e44e99a6a4475e941  $labels" | sha256sum -c -
fi
img=$(docker inspect -f '{{.Image}}' "$gate")
pilot=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/pilot"}}{{.Source}}{{end}}{{end}}' "$gate")
test -d "$pilot/src/kreda"
test -f "$b/env-tf530-v1/pyvenv.cfg"
mkdir "$out"
docker run -d --name "$name" --pull=never --network none --cpus=2 \
  --mount "type=bind,src=$pilot,dst=/pilot,readonly" \
  --mount "type=bind,src=$b/env-tf530-v1,dst=/trainenv,readonly" \
  --mount "type=bind,src=$PWD,dst=/fit,readonly" --mount "type=bind,src=$out,dst=/fit-output" \
  --mount "type=bind,src=$PWD/../initial-collect,dst=/collector,readonly" \
  --mount "type=bind,src=$labels,dst=/inputs/labels.json,readonly" \
  --mount "type=bind,src=$archive,dst=/inputs/pairs.tar,readonly" \
  -e FIT_MODE="$mode" -e FIT_IMAGE="$img" -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint /bin/bash "$img" -ec '
    set -o pipefail
    mkdir -p /tmp/fit-src
    cp -r /pilot/src/. /tmp/fit-src/
    mkdir -p /tmp/fit-src/kreda/{rl,scorer}
    cp /fit/{learning,features,io,schema,collection,data,environment,evidence}.py /tmp/fit-src/kreda/rl/
    cp /fit/model.py /tmp/fit-src/kreda/scorer/
    export PYTHONPATH="/tmp/fit-src:/collector:/pilot:/fit${PYTHONPATH:+:$PYTHONPATH}"
    /trainenv/bin/python -u /fit/run.py "$FIT_MODE" /inputs/pairs.tar /inputs/labels.json /fit-output 2>&1 | tee /fit-output/run.log'
echo "Progress: docker logs -f --tail 20 $name"
