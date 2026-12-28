#!/usr/bin/env bash
# One explicit, non-overwriting H200 slot. Never queues additional trials.
set -euo pipefail
umask 077
base=$PWD
run=$1 rev=$2 tarsha=$3 slot=$4 task=$5 arm=$6 seed=$7 phase=$8
[[ $# = 8 && "$base" == /data/wyx/* && "$run" =~ ^vt_baselines_[0-9]{8}_[0-9]{6}$ ]]
[[ $rev =~ ^[a-f0-9]{40}$ && $tarsha =~ ^[a-f0-9]{64}$ && $slot =~ ^[0-7]$ ]]
[[ $arm == act || $arm == diffusion ]]
[[ $phase == check || $phase == train || $phase == validate ]]
[[ $seed =~ ^[0-2]$ ]]
if [[ $task == grasp_classify && $seed == 0 ]]; then
    platform=uni
    entry=train_univtac_vt.py
elif [[ $task =~ ^(cap|draw|dispense|gauze)$ ]]; then
    platform=fr3
    entry=train_fr3_vt.py
else
    exit 2
fi
root="$base/$run"
src="$root/sources/$tarsha"
echo "$tarsha  $src.tar" | sha256sum -c -
[[ $(cat "$src/revision") == "$rev" ]]
git get-tar-commit-id <"$src.tar" | grep -qx "$rev"
cd "$src"
(cd "$src" && sha256sum -c --quiet "$src/FILES.sha256")
cd "$base"
source casr_offline_env.sh
id=$(nvidia-smi -i "$slot" --query-gpu=uuid --format=csv,noheader)
[[ $id =~ ^GPU-[a-f0-9-]+$ ]]
exec 9>>"$base/campaign_locks/$(hostname)_$id.lock"
flock -n 9 || exit 77
[[ -z "$(nvidia-smi -i "$id" --query-compute-apps=pid --format=csv,noheader)" ]]
used=$(nvidia-smi -i "$id" --query-gpu=memory.used --format=csv,noheader,nounits)
(( used < 1024 ))
key="$task"_"$arm"_s"$seed"
exec 8>>"$root/control/$key.lock"
flock -n 8 || exit 78
out=$root/$platform/models
if [[ $phase == train ]]; then
    test -s "$root/$platform/preflight/$task/$rev/$(printf '%s_s%s' "$arm" "$seed").json"
    [[ ! -e "$out/$task/$(printf '%s_s%s' "$arm" "$seed")" ]]
fi
export CUDA_VISIBLE_DEVICES="$id" CASR_GIT_REVISION="$rev" CASR_ARCHIVE="$tarsha"
export PATH="$base/pi01/env/bin:$PATH" PYTHONPATH="$src:$src/scripts:$base/pi01/lerobot-src"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export TMPDIR="$root/control/tmp_$id"
mkdir -p "$TMPDIR"
date -u
echo "$key $phase $slot $id $rev $tarsha"
nvidia-smi -i "$id" --query-gpu=name,uuid,driver_version,memory.free --format=csv
set -x
exec python -u "$src/scripts/$entry" --cache "$root/$platform/cache" --out "$out" \
    --task "$task" --policy "$arm" --seed "$seed" --phase "$phase"
