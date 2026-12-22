#!/usr/bin/env bash
# Run only finite batches on cards idle at submission. All files live in the project root.
set -euo pipefail
umask 077
root="$(realpath "${1:?development root}")"
host="${2:?training host}"; socket="${3:?SSH control socket}"; dest="${4:?private project}"
op="${5:?operation}"; name="${6:?job name}"; batch="${7:-32}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ && "$name" =~ ^[a-z0-9_]+$ ]]
[[ "$batch" == 32 || "$batch" == 16 || "$batch" == 8 ]]
cd "$(dirname "$0")/.."
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
case "$op" in
status)
    exec "${conn[@]}" "$host" "cd $dest && nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv; df -h .; for p in logs/${name}_*.log; do if test -f \"\$p\"; then echo \"\$p\"; tr '\\r' '\\n' < \"\$p\" |tail -n 4 |cut -c -190; fi; done" ;;
results)
    exec "${copy[@]}" --exclude=optimizer.pt --exclude=metadata.pt --exclude=model.safetensors \
        "$host:$dest/policy/$name/" "$root/policy/$name/" ;;
smoke|insert|recog|first|remaining|check) ;;
*) exit 2 ;;
esac
rev="$(git rev-parse HEAD)"
archive="$root/sources/pi_$rev.tar"
git archive "$rev" --format=tar --output="$archive" scripts tacloop
hash="$(sha256sum "$archive" | cut -d' ' -f1)"
"${copy[@]}" "$archive" "$host:$dest/sources/"
exec "${conn[@]}" "$host" "cd $dest && umask 077 && bash -s -- $op $name $batch $rev $hash" <<'REMOTE'
set -euo pipefail
mode="$1"; name="$2"; batch="$3"; rev="$4"
source casr_offline_env.sh
echo "$5  sources/pi_$rev.tar" | sha256sum -c -
env="$base/pi01"
test -f "$env/.ready"
pi="$env/TacMind/policy/openpi"
src="$base/pi_src/$name"
mkdir -p "$base/pi_src"
mkdir "$src"
tar -xf "sources/pi_$rev.tar" -C "$src"
export PYTHONPATH="$src:$env/TacMind:$pi/src:$pi/packages/openpi-client/src:$pi/scripts:$env/lerobot-src"
export PATH="$env/env/bin:$PATH" OPENPI_DATA_HOME="$env/pi05cache" CASR_GIT_REVISION="$rev"
export JAX_PLATFORMS=cpu WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export TQDM_MININTERVAL=15 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 < 1024 && $3+0 < 10 {print $1}')
jobs=(precision/04:0 dynamic/00:0 precision/04:1 dynamic/00:1 precision/04:2 dynamic/00:2)
args=(--steps 8000)
case "$mode" in
    smoke|check)
        jobs=(precision/04:0); args=(--steps 4)
        if [[ "$mode" == check ]]; then args+=(--verify-input); fi ;;
    first) jobs+=(recog/03:0 recog/07:0) ;;
    remaining) jobs=(recog/03:1 recog/07:1 recog/03:2 recog/07:2) ;;
    recog) jobs=(recog/03:0 recog/07:0 recog/03:1 recog/07:1 recog/03:2 recog/07:2) ;;
esac
(( ${#free[@]} >= ${#jobs[@]} )) || { echo "too few free cards"; exit 2; }
pids=()
for job in "${jobs[@]}"; do
    task="${job%:*}"; seed="${job#*:}"
    gpu="${free[${#pids[@]}]}"
    log="logs/${name}_pi_${task/\//}_s$seed.log"
    [[ ! -e "$log" ]]
    echo "pi05 GPU $gpu $task $seed"
    CUDA_VISIBLE_DEVICES="$gpu" python -u "$src/scripts/train_tacmind_pi.py" --root "$base" \
        --task "$task" --out "$base/policy/$name" --seed "$seed" --batch "$batch" "${args[@]}" > "$log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for log in logs/"${name}_pi_"*.log; do echo "$log"; tr '\r' '\n' < "$log" |tail -n 10 |cut -c -240; done
exit "$rc"
REMOTE
