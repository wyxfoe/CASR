#!/usr/bin/env bash
# Each endpoint inherits authenticated packet streams. Send human-readable logs only on stderr.
set -euo pipefail
umask 077
kind="$1"; side="$2"; task="$3"; group="$4"; family="$5"; out="$6"
src="$(cd "$(dirname "$0")/.." && pwd)"
base="$(pwd -P)"
[[ "$out" =~ ^[a-z0-9_]+$ && "$group" =~ ^[a-z0-9_]+$ ]]
[[ "$task" == weight_classification || "$task" == hardness_classification || "$task" == pull_drawer ]]
[[ "$family" == fm || "$family" == pi || "$family" == rgb ]]
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MALLOC_ARENA_MAX=2
flags=(--task "$task" --group "$group")
if [[ "$family" == pi ]]; then flags+=(--pi); fi
if [[ "$kind" == model ]]; then
    if [[ "$side" == h200 ]]; then
        source "$base/casr_offline_env.sh"
        gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '$2+0<1024 && $3+0<10 {print $1}' | sort -nr | sed -n '1p')"
        test -n "$gpu"
        export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$src"
        if [[ "$family" == rgb ]]; then
            export PYTHONPATH="$src:$base/pi01/lerobot-src"
            export PATH="$base/pi01/env/bin:$PATH" WANDB_MODE=disabled
            echo "H200 RGB inference GPU $gpu"
            exec python -u "$src/scripts/native_rgb_worker.py" --root "$base" "${flags[@]}"
        fi
        if [[ "$family" == pi ]]; then
            env="$base/pi01"
            original="$base/ovpi/$group/${task}_seed0"
            if ! test -f "$original/scripts/train_openvitac_pi.py"; then original="$base/ovpi/$group/${task}_all"; fi
            cmp "$src/scripts/train_openvitac_pi.py" "$original/scripts/train_openvitac_pi.py"
            train="$original/examples/training"
            rt="$train/openpi_runtime"
            export PATH="$env/env/bin:$PATH" OPENPI_DATA_HOME="$env/pi05cache"
            export PYTHONPATH="$src:$original:$train:$rt/src:$rt/packages/openpi-client/src:$rt/scripts:$env/lerobot-src"
            export JAX_PLATFORMS=cpu WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
        fi
        exec python -u "$src/scripts/openvitac_native_worker.py" --root "$base" "${flags[@]}"
    fi
    [[ "$family" == fm && "$side" == local ]]
    exec "${CASR_TRAIN_PYTHON:-$HOME/miniforge3/envs/lfpilot/bin/python}" -u \
        "$src/scripts/openvitac_native_worker.py" --root "$base/native01" "${flags[@]}"
fi
[[ "$kind" == sim && "$7" == --accept-nvidia-eula ]]
release=1bf4d29a91eb52406919f4f6cd1e54e4e379e441
if [[ "$side" == l20 ]]; then
    cd "$base/ov61/source"
    [[ "$(cat UPSTREAM)" == "$release" ]]
    py="$base/ov61/python/bin/python"
    export OPENVITAC_ASSETS="$PWD/assets" PATH="$base/ov61/python/bin:$PATH"
    count=2
else
    [[ "$side" == local ]]
    cd "$base/OpenViTac"
    [[ "$(git rev-parse HEAD)" == "$release" ]]
    py="$PWD/.venv/bin/python"
    count=4
fi
dst="$base/native01/$out"
mkdir -p "$dst"
test ! -f "$dst/$task/$group/complete.json"
log="$(mktemp "$dst/${task}_${group}.XXXXXXXX.log")"
echo "SIMULATION $log"
ulimit -c 0
entry=eval_openvitac_native.py
if [[ "${CASR_OV_WAIT:-0}" == 1 && "$task" == hardness_classification ]]; then entry=openvitac_ipc.py; fi
OMNI_KIT_ACCEPT_EULA=YES "$py" -u "$src/scripts/$entry" --out "$dst" --limit "$count" \
    "${flags[@]}" > "$log" 2>&1 || {
    grep -E 'Error:|Timeout:|RESULT|START|Traceback' "$log" | tail -n 15
    tail -n 3 "$log"; exit 1
}
grep -E '^(RESULT|COMPLETE|PREFLIGHT)' "$log"
