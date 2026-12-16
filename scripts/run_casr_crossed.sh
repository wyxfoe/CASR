#!/usr/bin/env bash
# Keep license acceptance scoped to this invocation only.
set -euo pipefail
root="$(realpath "${1:?OpenViTac experiment directory}")"
name="${2:?cohort}"
count="${3:?training and validation group count}"
[[ "$name" =~ ^[a-z0-9_-]+$ && "$count" =~ ^[1-9][0-9]?$ ]]
if [[ "${4:-}" == "--accept-nvidia-eula" ]]; then
    export OMNI_KIT_ACCEPT_EULA=YES
elif [[ $# -gt 3 ]]; then
    exit 1
fi
project="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/crossed/$name"
mkdir -p "$out"
cd "$root/OpenViTac"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
log="$(mktemp "$out/collect.XXXXXXXX.log")"
echo "Log $log"
.venv/bin/python -u "$project/scripts/collect_casr_crossed.py" --out "$out" --groups "$count" >"$log" 2>&1 || {
    tail -n 35 "$log"
    exit 1
}
stamp="$(printf '%02d' "$count")"
test -s "$out/complete_$stamp.json"
grep '^FINISHED' "$log"
