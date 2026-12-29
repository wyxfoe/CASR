#!/usr/bin/env bash
# Controller only. The controller owns the GPU lease. Keep the historical host-wide Isaac lock.
set -euo pipefail
umask 077
base=${CASR_BASE:?}
root=${CASR_RUN:?}
rev=${CASR_GIT_REVISION:?}
uuid=${CASR_GPU_UUID:?}
task=${1:?expected grasp_classify or recog07}
shift
code=$(cd "$(dirname "$0")/../../.." && pwd -P)
[[ "$base" = /* && "$root" = /* && -d "$root" && "$rev" =~ ^[a-f0-9]{40}$ ]]
[[ "$task" == grasp_classify || "$task" == recog07 ]]
[[ "$uuid" == GPU-* && "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
lock="$base/campaign_locks/$(hostname)_isaac.lock"
if [[ -n ${CASR_ISAAC_LOCK_FD:-} ]]; then
    [[ "$CASR_ISAAC_LOCK_FD" =~ ^[0-9]+$ && "/proc/$$/fd/$CASR_ISAAC_LOCK_FD" -ef "$lock" ]]
    flock -n "$CASR_ISAAC_LOCK_FD" || exit 77
else
    exec 7>>"$lock"
    flock -n 7 || exit 77
fi
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$root/tmp/$task" XDG_CACHE_HOME="$root/tmp/$task/kit" CUDA_CACHE_PATH="$root/tmp/$task/cuda"
export TORCH_EXTENSIONS_DIR="$root/tmp/$task/extensions" TRITON_CACHE_DIR="$root/tmp/$task/triton"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
ulimit -c 0
sim="$base/isaac-sim-5.1.0"
py="$base/sim51/bin/python"
unit="$base/uni51"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" PYTHONPATH=""
if [[ "$task" == grasp_classify ]]; then
    export PATH="$unit/bin:$base/sim51/bin:/usr/local/cuda/bin:$PATH"
else
    export CUDA_HOME=/usr/local/cuda
    if [[ -x "$base/sim51/bin/nvcc" ]]; then export CUDA_HOME="$base/sim51"; fi
    lab="$base/TacMind/third_party/IsaacLab/source"
    export PATH="$base/sim51/bin:$CUDA_HOME/bin:$PATH"
    export PYTHONPATH="$base/cuda_core12:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$code/scripts:$code"
    export HDF5_PLUGIN_PATH="$base/sim51/lib/python3.11/site-packages/hdf5plugin/plugins"
fi
set +u
source "$sim/setup_conda_env.sh"
set -u
if [[ "$task" == grasp_classify ]]; then
    lab="$unit/IsaacLab/source"
    pkg="$unit/UniVTAC/third_party/TacEx/source"
    st="$unit/site"
    bundled="$sim/exts/omni.isaac.ml_archive/pip_prebundle"
    export PYTHONPATH="$code/scripts:$code:$unit/UniVTAC:$pkg/tacex:$pkg/tacex_assets:$pkg/tacex_uipc:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$unit/bridge:$bundled:$st:$PYTHONPATH"
    lib="$st/uipc/modules/Release/bin"
    for d in "$bundled"/nvidia/*/lib; do lib="$lib:$d"; done
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$lib:$bundled/cusparselt/lib"
    cd "$unit/UniVTAC"
else
    cd "$base/TacMind"
    export PYTHONPATH="$PWD:$PYTHONPATH"
fi
export LD_PRELOAD="$base/sim51/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$py" -u -m four_policy.sim.runner "$task" "$@"
