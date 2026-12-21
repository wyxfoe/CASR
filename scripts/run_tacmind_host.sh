#!/usr/bin/env bash
# Finite development jobs, invoked inside the offline project root.
set -euo pipefail
base="$(pwd -P)"
[[ "$base" = /data/wyx/* ]]
mode="${1:?prepare, train, or status}"
version="${2:?source revision}"
run="${3:?run name}"
[[ "$version" =~ ^[0-9a-f]{40}$ && "$run" =~ ^[a-z0-9_]+$ ]]
source casr_offline_env.sh
src="$base/src/$version"
export CASR_GIT_REVISION="$version" PYTHONPATH="$src"
if [[ ! -e "$src/ready" ]]; then
    mkdir -p "$base/src"
    mkdir "$src"
    tar -xf "sources/$version.tar" -C "$src"
    ln -s "$base/extras/runs" "$src/runs"
    ln -s "$base/extras/roboverse_learn" "$src/roboverse_learn"
    touch "$src/ready"
fi
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 < 1024 && $3+0 < 10 {print $1}')
(( ${#free[@]} > 0 )) || { echo "No idle GPU"; exit 2; }
echo "Using source $version and idle GPU pool ${free[*]}"
pids=()
wait_batch() {
    local rc=0 pid
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    pids=()
    return "$rc"
}
launch() {
    local name="$1" gpu="${free[${#pids[@]}]}"
    shift
    local log="logs/${run}_${mode}_$name.log"
    [[ ! -e "$log" ]]
    echo "GPU $gpu $name $log"
    CUDA_VISIBLE_DEVICES="$gpu" "$@" > "$log" 2>&1 &
    pids+=("$!")
    if (( ${#pids[@]} == ${#free[@]} )); then wait_batch; fi
}
prepare() {
    local task="$1"
    python -u "$src/scripts/audit_tacmind.py" "$base" "$task" --official "$base/extras" &&
    python -u "$src/scripts/tacmind_features.py" --root "$base" --cache "$base/cache_v1" --task "$task"
}
case "$mode" in
  sensor)
    for task in recog/03 recog/07 precision/04 dynamic/00; do
        for ref in template window; do
            launch "${task/\//}_$ref" python -u "$src/scripts/tacmind_tactile.py" \
                --root "$base" --task "$task" --ref "$ref" --out "$base/policy/$run"
        done
    done
    ;;
  history)
    for task in precision/04 dynamic/00 recog/03 recog/07; do
        for part in 0 1; do
            launch "${task/\//}_$part" python -u "$src/scripts/tacmind_history.py" \
                --root "$base" --task "$task" --shard "$part"
        done
    done
    ;;
  matched|looped)
    models=(vision query parallel hybrid)
    views=(repeat single shuffle)
    if [[ "$mode" == looped ]]; then models=(loop); views=(full); fi
    for model in "${models[@]}"; do
        for task in precision/04 dynamic/00 recog/03 recog/07; do
            launch "${task/\//}_$model" python -u "$src/scripts/train_tacmind.py" \
                --root "$base" --cache "$base/cache_v1" --task "$task" --mode "$model" \
                --out "$base/policy/$run" --seeds 0 1 2 --views "${views[@]}"
        done
    done
    ;;
  prepare|recog)
    tasks=(precision/04 dynamic/00)
    if [[ "$mode" == recog ]]; then tasks=(recog/03 recog/07); fi
    for task in "${tasks[@]}"; do launch "${task/\//}" prepare "$task"; done
    ;;
  train|recognize|insertion_seeds|recognition_seeds)
    tasks=(precision/04 dynamic/00)
    seeds=(0)
    if [[ "$mode" == recogn* ]]; then tasks=(recog/03 recog/07); fi
    if [[ "$mode" == *_seeds ]]; then seeds=(1 2); fi
    for seed in "${seeds[@]}"; do
        for model in vision parallel query hybrid; do
            for task in "${tasks[@]}"; do
                launch "${task/\//}_${model}_s$seed" python -u "$src/scripts/train_tacmind.py" \
                    --root "$base" --cache "$base/cache_v1" --task "$task" --mode "$model" \
                    --out "$base/policy/$run" --seed "$seed"
            done
        done
    done
    ;;
  *) echo "Unknown development job"; exit 2 ;;
esac
wait_batch
for path in logs/"${run}_${mode}_"*.log; do echo "$path"; tail -n 2 "$path"; done
