#!/usr/bin/env bash
# Wait for one already admitted fit. No fit or simulator is started by this command.
set -euo pipefail
umask 077
mode=$1
seed=$2
attempt=$3
gpu=$4
[[ "$mode" == D_SHORT || "$mode" == D_CUR ]]
[[ "$seed" =~ ^[012]$ && "$attempt" =~ ^[0-9]+$ ]]
cd "$CASR_RUN/src/$CASR_GIT_REVISION"
c="$CASR_RUN/control"
fit="fit_${mode}_s${seed}_$attempt"
[[ "$CASR_DIRECT_TEMPORAL" == 1 && -f "$c/leases/$fit/identity" ]]
[[ "$(cat "$c/leases/$fit/identity")" == "$CASR_GIT_REVISION $CASR_PACKAGE_SHA256 $gpu" ]]
while [[ ! -e "$c/leases/$fit/exitcode" ]];do
    kill -0 "$(cat "$c/leases/$fit/lease_pid")"
    sleep 4
done
[[ "$(cat "$c/leases/$fit/exitcode")" == 0 ]]
tag="${mode}_s${seed}_$attempt"
bash scripts/adaptive_lease.sh accept_"$tag" cpu python -u -m scripts.casr_direct_temporal.gates "$CASR_RUN" --accept "$mode" --seed "$seed"
bash scripts/adaptive_lease.sh deploy_"$tag" "$gpu" python -u scripts/adaptive_infer.py --run "$CASR_RUN" --task recog07 --seed "$seed" --check "$mode"
