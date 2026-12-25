#!/usr/bin/env bash
# Invoked once by the controller under recog07_freeze_lease.sh.
set -euo pipefail
umask 077
: "${CASR_GIT_REVISION:?}" "${CASR_GPU_UUID:?}" "${CASR_GRANT_SHA256:?}" "${CASR_PACKAGE_SHA256:?}"
code="$(pwd -P)"
run="$(dirname "$(dirname "$code")")"
base="$(dirname "$run")"
[[ "$code" == "$run/src/$CASR_GIT_REVISION" && "$run" == "$base/recog07_s3_r4_l16_freeze_20261227" ]]
[[ "${CUDA_VISIBLE_DEVICES:?}" == "$CASR_GPU_UUID" && "$CASR_GPU_UUID" == GPU-* ]]
[[ "$CASR_GRANT_SHA256" =~ ^[a-f0-9]{64}$ && $# == 10 ]]
export OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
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
exec "$py" -u "$code/scripts/recog07_freeze_rollout.py" "$@"
