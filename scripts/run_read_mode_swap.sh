#!/usr/bin/env bash
# Default: change only the inference read mode. --sample-both: export the two
# modes and eight paired latent draws per arm, checking the original native hash.
set -euo pipefail
set -C

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=${CODE:-$(dirname "$SCRIPT_DIR")}
PY=${PY:-/home/ubuntu/miniconda3/envs/tacloop/bin/python}
RUNS=${RUNS:-"$CODE/runs"}
CACHE=${CACHE:-'/Workspace_mount/tacloop/cache_all/ep*.npz'}
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export TACLOOP_JEPA_DIR=${TACLOOP_JEPA_DIR:-/Workspace_mount/tacloop/jepa}

case "${1:-}" in
  "")            OUT=${OUT:-"$RUNS/swap_logs"}; kind=swap ;;
  --sample-both) OUT=${OUT:-"$RUNS/sampling"}; kind=sample ;;
  *) echo "Usage: $0 [--sample-both]" >&2; exit 2 ;;
esac
mkdir -p "$OUT"

declare -A other=([A]=refresh [B]=fixed [C]=refresh [D]=fixed)
for arm in A B C D; do
  run="$RUNS/mech_$arm"
  destination="$run/eval_${other[$arm]}.json"
  if [[ $kind == sample ]]; then
    destination="$OUT/$arm"
    [[ -s "$run/eval_val.json" ]] || { echo "Missing native report for $arm" >&2; exit 1; }
  fi
  [[ -s "$run/policy.pt" ]] || { echo "Missing checkpoint for $arm" >&2; exit 1; }
  if [[ -e "$destination" || -e "$OUT/$arm.$kind.log" ]]; then
    echo "Refusing to overwrite $destination or $OUT/$arm.$kind.log" >&2
    exit 1
  fi
done

evaluate_arm() {
  local arm=$1 gpu=$2
  local run="$RUNS/mech_$arm" mode=${other[$arm]}
  local common=(--ckpt "$run/policy.pt" --cache "$CACHE" --split val --windows 128 --seed 0)
  if [[ $kind == sample ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$SCRIPT_DIR/eval_sampling.py" "${common[@]}" \
      --both-modes --reference "$run/eval_val.json" --out "$OUT/$arm"
    [[ -s "$OUT/$arm/fixed.json" && -s "$OUT/$arm/refresh.json" &&
       -s "$OUT/$arm/fixed.npz" && -s "$OUT/$arm/refresh.npz" ]]
  else
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$SCRIPT_DIR/audit_metrics.py" "${common[@]}" \
      --read-mode "$mode" --json "$run/eval_${mode}.json"
    [[ -s "$run/eval_${mode}.json" ]]
  fi
}

run_pair() {
  local left right failed=0
  evaluate_arm "$1" 0 > "$OUT/$1.$kind.log" 2>&1 & left=$!
  evaluate_arm "$2" 1 > "$OUT/$2.$kind.log" 2>&1 & right=$!
  wait "$left" || { echo "$1 failed (see $OUT/$1.$kind.log)" >&2; failed=1; }
  wait "$right" || { echo "$2 failed (see $OUT/$2.$kind.log)" >&2; failed=1; }
  if (( failed )); then return 1; fi
  echo "$1 and $2 completed"
}

run_pair A B
run_pair C D
if [[ $kind == sample ]]; then echo SAMPLING_DONE; else echo SWAP_DONE; fi
