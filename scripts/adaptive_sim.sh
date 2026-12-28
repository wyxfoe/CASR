#!/usr/bin/env bash
# One resident renderer, one project lease, one queue. Only a signed controller issues cases.
set -euo pipefail
umask 077
: "${CASR_RUN:?}" "${CASR_GIT_REVISION:?}" "${CASR_GPU_UUID:?}" "${CASR_LEASE:?}"
base=${CASR_BASE:?}
src="$(pwd -P)"
code="$src"
task=$1
sock=$2
work=$3
[[ "$src" == "$CASR_RUN/src/$CASR_GIT_REVISION" && "$work" == "$CASR_RUN"/queue_* && -S "$sock" ]]
[[ "$CASR_GPU_UUID" == GPU-* && "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$CASR_GPU_UUID" ]]
[[ ! -e "$work/STOP" && ! -e "$work/active.json" && ! -e "$work/ready.json" && ! -e "$work/done.json" ]]
exec 7>>"$base/campaign_locks/$(hostname)_isaac.lock"
flock -n 7 || exit 77
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
export XDG_CACHE_HOME="$CASR_RUN/tmp/kit"
mkdir -p "$XDG_CACHE_HOME" "$work"
if [[ "$task" == recog07 ]]; then
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    export CUDA_HOME=/usr/local/cuda
    if [[ -x "$base/sim51/bin/nvcc" ]]; then export CUDA_HOME="$base/sim51"; fi
    lab="$base/TacMind/third_party/IsaacLab/source"
    py="$base/sim51/bin/python"
    export PATH="$base/sim51/bin:$CUDA_HOME/bin:$PATH"
    export PYTHONPATH="$base/cuda_core12:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$code/scripts:$code"
    export HDF5_PLUGIN_PATH="$base/sim51/lib/python3.11/site-packages/hdf5plugin/plugins"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    set +u
    source "$base/isaac-sim-5.1.0/setup_conda_env.sh"
    set -u
    cd "$base/TacMind"
    ulimit -c 0
    export PYTHONPATH="$PWD:$PYTHONPATH"
    cpp="$(dirname "$(dirname "$(realpath "$py")")")/lib/libstdc++.so.6"
    if [[ -f "$cpp" ]]; then export LD_PRELOAD="$cpp${LD_PRELOAD:+:$LD_PRELOAD}"; fi
    exec "$py" -u "$code/scripts/adaptive_tac_rollout.py" --root "$base" --socket "$sock" --queue "$work"
elif [[ "$task" == univtac_grasp_classify ]]; then
    sim=$base/isaac-sim-5.1.0
    unit=$base/uni51
    export PATH="$unit/bin:$base/sim51/bin:/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" PYTHONPATH=""
    set +u
    source "$sim/setup_conda_env.sh"
    set -u
    lab="$unit/IsaacLab/source"
    pkg="$unit/UniVTAC/third_party/TacEx/source"
    st="$unit/site"
    bundled="$sim/exts/omni.isaac.ml_archive/pip_prebundle"
    export PYTHONPATH="$src/scripts:$src:$unit/UniVTAC:$pkg/tacex:$pkg/tacex_assets:$pkg/tacex_uipc:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$unit/bridge:$bundled:$st:$PYTHONPATH"
    lib="$st/uipc/modules/Release/bin"
    for d in "$bundled"/nvidia/*/lib; do lib="$lib:$d"; done
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$lib:$bundled/cusparselt/lib"
    export LD_PRELOAD="$base/sim51/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    ulimit -c 0
    cd "$unit/UniVTAC"
    exec "$base/sim51/bin/python" -u "$src/scripts/adaptive_lab_sim.py" \
         --root "$unit/UniVTAC" --socket "$sock" --queue "$work" --headless --device cuda:0 \
         --kit_args "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"
else
    exit 64
fi
