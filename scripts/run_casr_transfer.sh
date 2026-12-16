#!/usr/bin/env bash
# A bounded paired carry test. Kit license acceptance applies only to this process.
set -euo pipefail
root="$(realpath "${1:?OpenViTac experiment directory}")"
name="${2:?new run name}"
[[ "$name" =~ ^[a-z0-9_-]+$ ]]
if [[ "${3:-}" == "--accept-nvidia-eula" ]]; then
    export OMNI_KIT_ACCEPT_EULA=YES
elif [[ $# -gt 2 ]]; then
    echo "Unexpected flag $3" >&2
    exit 1
fi
project="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/closed_loop/$name"
[[ ! -e "$out" && ! -e "$out.log" ]]
mkdir -p "$root/closed_loop"
cd "$root/OpenViTac"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1
worker="${CASR_WORKER_PYTHON:-/home/sia/miniforge3/envs/lfpilot/bin/python}"
echo "Log $out.log"
set -o noclobber
.venv/bin/python -u "$project/scripts/openvitac_transfer.py" --root "$root" --out "$out" \
  --worker-python "$worker" > "$out.log" 2>&1 || {
    tail -n 40 "$out.log"
    exit 1
  }
test -s "$out/summary.json"
grep '^TRANSFER ' "$out.log"
