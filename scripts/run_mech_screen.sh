#!/bin/bash
# Mechanism screen: does tactile-conditioned video retrieval actually work?
#
# All four arms share everything except the two factors under test:
#   fusion   = vision (tactile never reaches the query) | query (tactile builds it)
#   read_mode= fixed  (query from H0, never re-read)    | refresh (query from H_k)
#
#   A = vision  + fixed    no tactile, no re-query
#   B = vision  + refresh  re-query, still no tactile
#   C = query   + fixed    tactile, no re-query
#   D = query   + refresh  full CASR
#
# Fixed for every arm: K=4, 3 shared blocks (12 effective), identical integrator,
# identical step/bs budget, one seed. test split is never touched here.
set -u
PY=/home/ubuntu/miniconda3/envs/tacloop/bin/python
CODE=/Workspace_mount/tacloop/code2
export PYTHONPATH=$CODE
export TACLOOP_JEPA_DIR=/Workspace_mount/tacloop/jepa
CACHE='/Workspace_mount/tacloop/cache_all/ep*.npz'
TOK=/Workspace_mount/tacloop/runs/tactile_ae_v3.pt
STEPS=${STEPS:-1500}
BS=${BS:-8}
SEED=${SEED:-0}
OUT=/Workspace_mount/tacloop/runs/mech
mkdir -p "$OUT"
cd "$CODE" || exit 1
LOG=/tmp/mech.log
: > "$LOG"

run_arm() {  # $1=arm $2=fusion $3=read_mode $4=gpu
  local arm=$1 fusion=$2 mode=$3 gpu=$4
  echo "=== $arm fusion=$fusion read_mode=$mode gpu$gpu ===" >> "$LOG"
  # --name drives the run directory; the trainer rejects an --out outside it, so the
  # checkpoint lands in $OUT/$arm/policy.pt and the manifest sits beside it.
  CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/train_policy.py \
    --cache "$CACHE" --tok "$TOK" \
    --n_loops 4 --fusion "$fusion" --read_mode "$mode" \
    --steps "$STEPS" --bs "$BS" --seed "$SEED" \
    --name "mech_$arm" > "$OUT/$arm.log" 2>&1
  echo "$arm exit=$? $(grep 'val loss' "$OUT/$arm.log" | tail -1)" >> "$LOG"
}

run_arm A vision  fixed   0 & run_arm B vision  refresh 1 & wait
run_arm C query   fixed   0 & run_arm D query   refresh 1 & wait
echo ALL_DONE >> "$LOG"
