#!/bin/bash
# Part 3.1: re-evaluate each existing checkpoint under the OTHER read mode.
# Checkpoints are never modified; only the inference-time read_mode changes, so any
# difference is caused by how the query is formed, not by different weights.
#   A fixed  -> refresh      C fixed  -> refresh
#   B refresh-> fixed        D refresh-> fixed
set -u
PY=/home/ubuntu/miniconda3/envs/tacloop/bin/python
export PYTHONPATH=/Workspace_mount/tacloop/code2
export TACLOOP_JEPA_DIR=/Workspace_mount/tacloop/jepa
CODE=/Workspace_mount/tacloop/code2
CACHE='/Workspace_mount/tacloop/cache_all/ep*.npz'
OUT=/Workspace_mount/tacloop/runs/swap
mkdir -p "$OUT"
cd "$CODE" || exit 1

ev() {  # $1=arm $2=mode $3=gpu
  CUDA_VISIBLE_DEVICES=$3 $PY -u scripts/audit_metrics.py \
    --ckpt "runs/mech_$1/policy.pt" --cache "$CACHE" --split val --windows 128 \
    --read-mode "$2" --json "runs/mech_$1/eval_${2}.json" > "$OUT/$1.$2.log" 2>&1
  echo "$1 $2 exit=$?"
}

ev A refresh 0 & ev B fixed 1 & wait
ev C refresh 0 & ev D fixed 1 & wait
echo SWAP_DONE
