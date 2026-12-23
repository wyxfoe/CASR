#!/usr/bin/env bash
# File descriptors 3 and 4 are numerical packets. All diagnostics go to stderr.
set -euo pipefail
umask 077
side="$1"; op="$2"; name="$3"; task="$4"; rev="$5"
mode="${6:-pi05}"; group="${7:-pi01dev}"
src="$PWD/pi_control/$rev"
if [[ "$side" == model ]]; then
    source casr_offline_env.sh
    env="$base/pi01"
    pi="$env/TacMind/policy/openpi"
    export PYTHONPATH="$src:$env/TacMind:$pi/src:$pi/packages/openpi-client/src:$pi/scripts:$env/lerobot-src"
    export PATH="$env/env/bin:$PATH" OPENPI_DATA_HOME="$env/pi05cache"
    export JAX_PLATFORMS=cpu WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
    gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0<1024 && $3+0<10 {print $1}' | sort -nr | sed -n '1p')"
    test -n "$gpu"
    export CUDA_VISIBLE_DEVICES="$gpu"
    echo "Inference on H200 $gpu"
    if [[ "$mode" != pi05 ]]; then
        export PYTHONPATH="$src:$env/lerobot-src"
        exec python -u "$src/scripts/tacmind_rgb_worker.py" --root "$base" --task "$task" --policy "$mode" --group "$group"
    fi
    exec python -u "$src/scripts/tacmind_pi_worker.py" --root "$base" --task "$task"
fi
ref="$PWD/sources/pi_control_${rev}_${task/\//}.npz"
args=(--task "$task" --reference "$ref")
if [[ "$mode" != pi05 ]]; then
    args=(--task "$task" --reference "$PWD/sources/$8" --mode "$mode" --group "$group")
fi
if [[ "$op" == check ]]; then
    exec worker/bin/python -u "$src/scripts/eval_tacmind_pi.py" --root "$PWD" "${args[@]}" --check
fi
[[ "$op" == run && "$side" == sim ]]
export TMPDIR="$PWD/tmp" CUDA_HOME=/usr/local/cuda MALLOC_ARENA_MAX=2
if test -x sim51/bin/nvcc; then export CUDA_HOME="$PWD/sim51"; fi
lab="$PWD/TacMind/third_party/IsaacLab/source"
export PYTHONPATH="$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks"
if test -d cuda_core12/cuda/core; then export PYTHONPATH="$PWD/cuda_core12:$PYTHONPATH"; fi
exec bash "$src/scripts/run_tacmind_sim.sh" "$PWD" "$name" pi --accept-nvidia-eula "${args[@]}" --trace
