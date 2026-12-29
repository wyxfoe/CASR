#!/usr/bin/env bash
# Run only the supplemental external ACT adapter, inside a per-UUID lease.
set -euo pipefail
umask 077
: "${CASR_RUN:?}" "${CASR_BASE:?}" "${CASR_GIT_REVISION:?}" "${CASR_GPU_UUID:?}" "${CASR_LEASE:?}"
base="$CASR_BASE"
root="$CASR_RUN"
code="$(pwd -P)"
queue="$root/control/act"
[[ "$code" == "$root/src/$CASR_GIT_REVISION" && "$CASR_GPU_UUID" == GPU-* ]]
[[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$CASR_GPU_UUID" ]]
[[ -s "$root/control/preflight01.json" && -s "$root/control/frozen_plan.json" ]]
for name in STOP active.json done.json ready.json; do
    [[ ! -e "$queue/$name" ]]
done
exec 7>>"$base/campaign_locks/$(hostname)_isaac.lock"
flock -n 7 || exit 77
mkdir -p "$queue" "$root/tmp/kit"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
export XDG_CACHE_HOME="$root/tmp/kit" OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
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
exec "$py" -u "$code/scripts/paper_nf/A/act.py" run --root "$root/inputs" \
    --worker "$base/worker/bin/python" --preflight "$root/control/preflight01.json" \
    --revision "$CASR_GIT_REVISION" --queue "$queue"
