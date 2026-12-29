#!/usr/bin/env bash
# Called by the controller inside a dedicated physical GPU lease.
set -euo pipefail
base="$CASR_BASE"
[[ "$CASR_GPU_UUID" == GPU-* && "$CASR_GPU_UUID" == "$CUDA_VISIBLE_DEVICES" ]]
export PYTHONPATH="$PWD/scripts:$PWD:$base/pi01/lerobot-src"
export TORCH_HOME="$base/cache/torch" HF_HOME="$base/cache/huggingface"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HDF5_PLUGIN_PATH="$base/pi01/env/lib/python3.11/site-packages/hdf5plugin/plugins"
exec "$base/pi01/env/bin/python" -u -m four_policy.master.bridge model "$CASR_RUN" "$1" "$2"
