#!/usr/bin/env bash
# Run D03 in OpenViTac's own Kit environment. A new output name is required.
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
sim="$(realpath "${1:?OpenViTac path}")"
out="$(realpath -m "${2:?output directory}")"
[[ "${3:-}" == "--accept-nvidia-eula" ]] || exit 2
shift 3
[[ ! -e "$out" && ! -e "$out.log" ]]
cd "$sim"
set -o noclobber
OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -u "$project/scripts/openvitac_commands.py" --out "$out" "$@" > "$out.log" 2>&1 || {
    tail -n 30 "$out.log"
    exit 1
  }
test -s "$out/complete.json"
grep '^D03 ' "$out.log"
