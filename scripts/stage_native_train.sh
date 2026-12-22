#!/usr/bin/env bash
# Copy only a complete native command cohort and run the original four policies offline.
set -euo pipefail
umask 077
root="$(realpath "${1:?native data}")"
host="${2:?training host}"; socket="${3:?SSH control socket}"; dest="${4:?offline root}"
op="${5:?fit, results, status}"; run="${6:?run id}"; task="${7:?task}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$run" =~ ^[a-z0-9_]+$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$task" == weight_classification || "$task" == hardness_classification || "$task" == pull_drawer ]]
cd "$(dirname "$0")/.."
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
case "$op" in
    status)
        exec "${conn[@]}" "$host" "cd $dest && nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv && find logs -name '${run}_${task}_*.log' -print -exec tail -n 2 {} \;" ;;
    results)
        "${copy[@]}" "$host:$dest/policy/$run/$task/" "$root/$run/$task/"
        exec "${copy[@]}" --include=complete.json --include=sensor.npz --exclude='*' \
            "$host:$dest/native/$run/cache/$task/" "$root/cache/$task/" ;;
    fit|seed0) ;;
    *) exit 2 ;;
esac
test -s "$root/$task/complete.json"
rev="$(git rev-parse HEAD)"
archive="$root/native_$rev.tar"
if [[ ! -e "$archive" ]]; then git archive --format=tar --output="$archive" "$rev" scripts tacloop; fi
hash="$(sha256sum "$archive" | cut -d' ' -f1)"
"${copy[@]}" "$archive" "$host:$dest/sources/"
"${copy[@]}" "$root/$task/" "$host:$dest/native/$run/record/$task/"
exec "${conn[@]}" "$host" "cd $dest && umask 077 && bash -s -- $rev $run $task $hash $op" <<'REMOTE'
set -euo pipefail
rev="$1"; run="$2"; task="$3"
source casr_offline_env.sh
blob="sources/native_$rev.tar"
echo "$4  $blob" | sha256sum -c -
top="$base/native/$run"
src="$top/src_$task"
mkdir "$src"
tar -xf "$blob" -C "$src"
ln -s "$base/extras/runs" "$src/runs"
ln -s "$base/extras/roboverse_learn" "$src/roboverse_learn"
export PYTHONPATH="$src" CASR_GIT_REVISION="$rev"
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 < 1024 && $3+0 < 10 {print $1}' |sort -nr)
(( ${#free[@]} >= 4 )) || { echo "not enough idle GPUs"; exit 2; }
echo "training $task, available cards ${free[*]}"
cmd=(python -u "$src/scripts/train_openvitac_native.py" --root "$top/record" --cache "$top/cache"
     --task "$task" --out "$base/policy/$run")
if [[ "$5" == seed0 ]]; then
    cmd[2]="$src/scripts/openvitac_seed0.py"
fi
log="logs/${run}_${task}_prepare.log"
[[ ! -e "$log" ]]
CUDA_VISIBLE_DEVICES="${free[0]}" "${cmd[@]}" > "$log" 2>&1 || { tail -n 18 "$log"; exit 1; }
pids=()
for arm in vision parallel query hybrid; do
    gpu="${free[${#pids[@]}]}"
    log="logs/${run}_${task}_$arm.log"
    [[ ! -e "$log" ]]
    echo "GPU $gpu $task $arm"
    CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" --mode "$arm" > "$log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for log in logs/"${run}_${task}_"*.log; do echo "$log"; tail -n 6 "$log"; done
exit "$rc"
REMOTE
