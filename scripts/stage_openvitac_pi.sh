#!/usr/bin/env bash
# Native OpenViTac PyTorch recipe, isolated from the TacMind OpenPI code and Python overlay.
set -euo pipefail
umask 077
root="$(realpath "${1:?OpenViTac root}")"
host="${2:?host}"; socket="${3:?control path}"; dest="${4:?offline project}"
op="${5:?smoke, seed0, remaining, all, status, or results}"
run="${6:?group}"; task="${7:?task}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$run" =~ ^[a-z0-9_]+$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$task" == weight_classification || "$task" == hardness_classification || "$task" == pull_drawer ]]
cd "$(dirname "$0")/.."
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=600 -e "${conn[*]}")
case "$op" in
    status)
        exec "${conn[@]}" "$host" "cd $dest; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv; df -h .; for f in logs/${run}_${task}_pi*.log; do if test -f \"\$f\"; then echo \"\$f\"; tr '\\r' '\\n' < \"\$f\"|tail -n 4|cut -c -186; fi; done" ;;
    results)
        path="$root/native01/$run/$task"
        "${copy[@]}" --exclude=model.safetensors --exclude=optimizer.pt --exclude=metadata.pt \
            "$host:$dest/policy/$run/$task/" "$path/"
        "${conn[@]}" "$host" "cd $dest/policy/$run/$task && sha256sum pi05_s*/checkpoints/pi05/run/8000/model.safetensors" |
        while read -r hash file; do
            [[ "$hash" =~ ^[a-f0-9]{64}$ && "$file" =~ ^pi05_s[012]/checkpoints/pi05/run/8000/model.safetensors$ ]]
            f="$path/${file%%/*}/weights.sha256"
            if [[ -f "$f" ]]; then [[ "$(cat "$f")" == "$hash" ]]; else echo "$hash" > "$f"; fi
        done
        exit ;;
    smoke|seed0|remaining|all) ;;
    *) exit 2 ;;
esac
release=1bf4d29a91eb52406919f4f6cd1e54e4e379e441
rev="$(git rev-parse HEAD)"
a="$root/native01/ovpi_$release.tar"
b="$root/native01/code_$rev.tar"
if ! test -f "$a"; then git -C "$root/OpenViTac" archive --format=tar --output="$a" "$release" examples/training; fi
if ! test -f "$b"; then git archive --format=tar --output="$b" "$rev" scripts tacloop; fi
h0="$(sha256sum "$a" |cut -d' ' -f1)"
h1="$(sha256sum "$b" |cut -d' ' -f1)"
"${copy[@]}" "$a" "$b" "$host:$dest/sources/"
folder="$root/native01/$task"
if [[ "$op" == smoke ]]; then
    "${copy[@]}" "$folder"/manifest.json "$folder"/demo_{13,16,03}.{json,npz} "$host:$dest/native/stage01/record/$task/"
else
    test -s "$folder/complete.json"
    "${copy[@]}" "$folder/" "$host:$dest/native/stage01/record/$task/"
fi
exec "${conn[@]}" "$host" "cd $dest && umask 077 && bash -s -- $rev $release $h0 $h1 $op $run $task" <<'REMOTE'
set -euo pipefail
rev="$1"; release="$2"; op="$5"; run="$6"; task="$7"
source casr_offline_env.sh
echo "$3  sources/ovpi_$release.tar" | sha256sum -c -
echo "$4  sources/code_$rev.tar" | sha256sum -c -
env="$base/pi01"
test -f "$env/.ready"
src="$base/ovpi/$run/${task}_$op"
mkdir -p "$base/ovpi/$run"
mkdir "$src"
tar -xf "sources/ovpi_$release.tar" -C "$src"
tar -xf "sources/code_$rev.tar" -C "$src"
train="$src/examples/training"
runtime="$train/openpi_runtime"
cp -R "$env/env/lib/python3.11/site-packages/transformers" "$src/transformers"
cp -R "$runtime/src/openpi/models_pytorch/transformers_replace/." "$src/transformers/"
export PYTHONPATH="$src:$train:$runtime/src:$runtime/packages/openpi-client/src:$runtime/scripts:$env/lerobot-src"
export PATH="$env/env/bin:$PATH" OPENPI_DATA_HOME="$env/pi05cache" CASR_GIT_REVISION="$rev"
export OPENVITAC_REV="$release" JAX_PLATFORMS=cpu WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 TQDM_MININTERVAL=15 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 < 1024 && $3+0 < 10 {print $1}' | sort -nr)
args=()
case "$op" in
    smoke) seeds=(0); args+=(--smoke) ;;
    seed0) seeds=(0) ;;
    remaining) seeds=(1 2) ;;
    all) seeds=(0 1 2) ;;
esac
(( ${#free[@]} >= ${#seeds[@]} )) || { echo "too few idle GPUs"; exit 2; }
pids=()
for seed in "${seeds[@]}"; do
    gpu="${free[${#pids[@]}]}"
    log="logs/${run}_${task}_pi05_s$seed.log"
    [[ ! -e "$log" ]]
    echo "OpenViTac GPU $gpu $task $seed"
    CUDA_VISIBLE_DEVICES="$gpu" python -u "$src/scripts/train_openvitac_pi.py" --root "$base" \
        --record "$base/native/stage01/record" --task "$task" --out "$base/policy/$run" \
        --seed "$seed" "${args[@]}" > "$log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for seed in "${seeds[@]}"; do tr '\r' '\n' < "logs/${run}_${task}_pi05_s$seed.log" |tail -n 14|cut -c -200; done
exit "$rc"
REMOTE
