#!/usr/bin/env bash
set -euo pipefail
base=/root/.cache/modelscope/wade/training
original=wade-refresh-016-1000-npu5-v1
root="$base/refresh-016-1000-v1"
p="$base/refresh-016-parallel-v1"
prefix=wade-refresh-016-par
src() { docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$1\"}}{{.Source}}{{end}}{{end}}" "$original"; }
job=$(src /job)
model=$(src /model)
batch=$(src /out)
pilot=$(src /pilot)
env=$(src /trainenv)
phase=$(src /phase)
galaxy=$(src /galaxy)
img=$(docker inspect -f '{{.Image}}' "$original")
[[ "$model" == "$root/merged" && "$batch" == "$root/batch" ]]
[[ "$(docker inspect -f '{{.State.Running}}' "$original")" == true ]] || { echo 'STOP: original collector not running'; exit 1; }
test -s "$batch/schedule.json"
test -s "$job/refresh.py"
mkdir -p "$p"
exec 9>"$p/launch.lock"
flock -n 9 || { echo 'Another launcher is active'; exit 1; }
idle() {
  grep -Eq "No running processes found in NPU $1([ |]|$)" <<<"$info" &&
    grep -Eq "^\|[[:space:]]*$1[[:space:]]+910B4[[:space:]]*\|[[:space:]]*OK " <<<"$info"
}
if [[ ! -f "$p/plan.json" ]]; then
  info=$(npu-smi info)
  avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  max=$(( (avail/1048576 - 16)/40 ))
  cards=()
  for i in 0 1 2 3 4 6 7; do
    if ! idle "$i"; then echo "SKIP npu$i: busy or health not confirmed"; continue; fi
    if (( ${#cards[@]} >= max )); then echo "SKIP npu$i: host RAM reserve"; continue; fi
    cards+=("$i")
  done
  ((${#cards[@]})) || { echo 'No healthy idle helper with enough host RAM; original unchanged'; exit 1; }
  python3 "$PWD/split.py" plan "$batch" "$p" "${cards[@]}"
fi
mapfile -t cards < <(python3 -c 'import json,sys;print(*json.load(open(sys.argv[1]))["cards"],sep="\n")' "$p/plan.json")
for i in "${cards[@]}"; do
  [[ "$i" =~ ^[0123467]$ ]]
  name="$prefix-npu$i"
  if docker inspect "$name" >/dev/null 2>&1; then
    docker inspect -f '{{.Name}} existing: {{.State.Status}} exit={{.State.ExitCode}}' "$name"
    continue
  fi
  info=$(npu-smi info)
  idle "$i" || { echo "STOP: planned npu$i no longer idle; rerun after clearing it"; exit 1; }
  mkdir -p "$p/npu$i"
  docker run -d --name "$name" --pull=never --network none --shm-size=2g --memory=40g \
    --device="/dev/davinci$i" --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$model:/model:ro" \
    -v "$pilot:/pilot:ro" -v "$env:/trainenv:ro" -v "$phase:/phase:ro" -v "$galaxy:/galaxy:ro" \
    -v "$job:/job:ro" -v "$PWD:/assist:ro" -v "$p/plan.json:/assignment/plan.json:ro" \
    -v "$batch:/original:ro" -v "$p/npu$i:/out" -e IMAGE_ID="$img" -e WORKER_CARD="$i" \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e WADE_REFRESH_RUNNER=/assist/worker.py \
    -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 --entrypoint /bin/bash "$img" /assist/inside.sh
done
if ! docker inspect "$prefix-export" >/dev/null 2>&1; then
  docker run -d --name "$prefix-export" --network none --pull=never \
    -v "$PWD:/assist:ro" -v "$batch:/original:ro" -v "$p:/parallel" \
    --entrypoint /usr/local/python3.11.14/bin/python3 "$img" -Bu /assist/split.py monitor
fi
echo "Progress: docker logs --tail 15 -f $prefix-export"
