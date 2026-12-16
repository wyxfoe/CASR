#!/usr/bin/env bash
# OpenViTac Python policies consume actions every other simulator tick themselves.
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
root="$(realpath "${1:?workspace with OpenViTac checkout, checkpoints and outputs}")"
name="${2:?new run id}"
task="${3:?OpenViTac CLI task}"
model="${4:?checkpoint directory or expert}"
seeds="${5:-0}"
execute="${6:-8}"
[[ "$name" =~ ^[a-z0-9_-]+$ ]]
[[ "$model" =~ ^[a-z0-9_-]+$ ]]
[[ "$task" =~ ^(pull_drawer|hardness_classification|weight_classification)$ ]]
[[ "$seeds" =~ ^[0-9.,]+$ ]]
[[ "$execute" =~ ^[0-9]+$ ]]
args=()
shift "$(( $# < 6 ? $# : 6 ))"
for arg in "$@"; do
  case "$arg" in
    --accept-nvidia-eula) export OMNI_KIT_ACCEPT_EULA=YES ;;
    --no-video) args+=(--no-video) ;;
    --procedural) args+=(--optical-backend procedural) ;;
    *) echo "Unexpected option $arg" >&2; exit 1 ;;
  esac
done
dir="$root/closed_loop/$name"
mkdir -p "$root/closed_loop"
mkdir "$dir"
cd "$root/OpenViTac"
export PYTHONPATH="$project/scripts:$project/../tac-loop/latent-A2A:$PWD"
export OVT_TRACE="$dir/trace" OVT_EXEC="$execute" OVT_DRAW=0
export OVT_CHECKPOINT="$root/$model/policy.pt"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
policy=expert
if [[ "$model" != "expert" ]]; then
  test -f "$OVT_CHECKPOINT"
  sha256sum "$OVT_CHECKPOINT" > "$dir/checkpoint.sha256"
  policy=openvitac_policy:FMPolicy
fi
printf "%s\n" "$task $model seeds=$seeds execute=$execute" > "$dir/config.txt"
git rev-parse HEAD >> "$dir/config.txt"
sha256sum "$project/scripts/openvitac_policy.py" "$project/scripts/openvitac_fm.py" >> "$dir/config.txt"
echo "$dir"
.venv/bin/openvitac eval "$task" --policy "$policy" --sensor gsmini \
  --out "$dir" --seeds "$seeds" --record-every 2 "${args[@]}" > "$dir/console.log" 2>&1 || {
    tail -35 "$dir/console.log"
    exit 1
  }
tail -12 "$dir/console.log"
find "$dir" -name summary.json -print
