#!/usr/bin/env bash
# Run only inside the controller's per-UUID lease. Use the original machine-wide Isaac lock.
set -euo pipefail
umask 077
: "${CASR_RUN:?}" "${CASR_GIT_REVISION:?}" "${CASR_GPU_UUID:?}" "${CASR_LEASE:?}"
base=${CASR_BASE:?}
code="$(pwd -P)"
[[ $# == 3 && "$1" == recog07 && -d "$CASR_LEASE" ]]
sock=$2
work=$3
[[ "${CASR_RUN##*/}" =~ ^table3_[0-9]{8}_[0-9]{6}$ && "$code" == "$CASR_RUN/src/$CASR_GIT_REVISION" ]]
[[ "${work%/*}" == "$CASR_RUN" && "${work##*/}" =~ ^queue_[A-Za-z0-9_-]+$ && ! -L "$work" ]]
[[ "${sock%/*}" == "$CASR_RUN" && -S "$sock" && ! -L "$sock" ]]
[[ "$CASR_GPU_UUID" == GPU-* && "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$CASR_GPU_UUID" ]]
for f in STOP active.json ready.json done.json; do [[ ! -e "$work/$f" && ! -L "$work/$f" ]]; done
exec 7>>"$base/campaign_locks/$(hostname)_isaac.lock"
flock -n 7 || exit 77
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
export XDG_CACHE_HOME="$CASR_RUN/tmp/kit" CUDA_CACHE_PATH="$CASR_RUN/tmp/kit/cuda"
mkdir -p "$XDG_CACHE_HOME" "$work"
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
exec "$py" -u -m table3.rollout.consumer --root "$base" --socket "$sock" --queue "$work"
