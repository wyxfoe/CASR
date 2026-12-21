#!/usr/bin/env bash
# Run from a private project directory on the offline training host.
set -euo pipefail
umask 077
base="$(pwd -P)"
[[ "$base" = /data/wyx/* ]]
export HOME="$base/home" TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" \
  HF_HOME="$base/cache/huggingface" TORCH_HOME="$base/cache/torch" \
  TRITON_CACHE_DIR="$base/cache/triton" CUDA_CACHE_PATH="$base/cache/cuda" \
  TACLOOP_JEPA_DIR="$base/jepa" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" logs
export PATH="$base/worker/bin:$PATH"
if [[ "${1:-}" == "install" ]]; then
    (cd offline && sha256sum -c SHA256SUMS)
    mkdir worker extras
    tar -I zstd -xf offline/worker.tar.zst -C worker
    tar -xf offline/extras.tar -C extras
    "$base/worker/bin/python" "$base/worker/bin/conda-unpack"
    "$base/worker/bin/python" -c 'import torch, cv2, av, h5py, hdf5plugin, transformers; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv
fi
