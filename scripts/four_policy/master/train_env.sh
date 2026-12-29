#!/usr/bin/env bash
# Source code, cache and model weights have distinct immutable roots.
set -euo pipefail
base="${CASR_BASE:?}"
export PYTHONPATH="$PWD/scripts:$PWD:$base/pi01/lerobot-src"
export TORCH_HOME="$base/cache/torch" HF_HOME="$base/cache/huggingface" OMP_NUM_THREADS=1
export HDF5_PLUGIN_PATH="$base/pi01/env/lib/python3.11/site-packages/hdf5plugin/plugins"
export CASR_ARCHIVE="$(cut -d' ' -f1 archive.sha256)"
py="$base/pi01/env/bin/python"
if [[ "$1" == prepare ]]; then
    [[ "$CASR_GPU_UUID" == cpu && ! -e "$CASR_RUN/cache/recog07/complete.json" ]]
    exec "$py" -u -m four_policy.recog_dp.prepare --root "$base" --cache "$CASR_RUN/cache/recog07" --workers 4
fi
[[ "$CASR_GPU_UUID" == GPU-* && "$CUDA_VISIBLE_DEVICES" == "$CASR_GPU_UUID" ]]
exec "$py" -u -m four_policy.master.fit "$@"
