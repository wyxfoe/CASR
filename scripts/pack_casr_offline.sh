#!/usr/bin/env bash
# Package the isolated CASR training environment and model dependencies on a connected host.
# No home caches, source credentials or simulator binaries are included.
set -euo pipefail
umask 077
root="$(realpath "${1:?development root}")"
uv="$(realpath "${2:?uv executable}")"
source="$(realpath "${3:?RoboVerse root}")"
project="$(cd "$(dirname "$0")/.." && pwd)"
dst="$root/offline"
work="$root/worker126"
mkdir -p "$dst"
if [[ ! -f "$dst/worker.tar.zst" ]]; then
    if [[ ! -x "$work/bin/python" ]]; then
        conda create --offline --no-default-packages -y --prefix "$work" python=3.10.22 pip
    fi
    "$uv" pip install --python "$work/bin/python" --torch-backend=cu126 \
        torch==2.7.0+cu126 torchvision==0.22.0+cu126 numpy==1.26.4 h5py==3.16.0 \
        hdf5plugin==7.1.0 opencv-python-headless==4.11.0.86 av==15.1.0 pyarrow==25.0.1 \
        transformers==4.57.6 huggingface-hub==0.36.2 einops==0.8.2 scipy==1.15.3 \
        pillow==12.3.0 conda-pack pytest
    "$uv" pip check --python "$work/bin/python"
    "$work/bin/python" -c "import torch, torchvision, transformers, cv2, av, hdf5plugin, h5py, numpy; print(torch.__version__)"
    "$uv" pip freeze --python "$work/bin/python" > "$dst/requirements.txt"
    "$work/bin/conda-pack" -p "$work" -o "$root/worker126.tar" --format tar
    zstd -4 -T6 "$root/worker126.tar" -o "$dst/worker.tar.zst.part"
    mv "$dst/worker.tar.zst.part" "$dst/worker.tar.zst"
fi
if [[ ! -f "$dst/extras.tar" ]]; then
    tar -cf "$dst/extras.tar" -C "$project" runs/tactile_ae_v3.pt \
        -C "$source" roboverse_learn/il/utils/models/{flow_net,layers}.py \
        roboverse_learn/il/policies/dp/models/diffusion/positional_embedding.py \
        -C "$root/TacMind" benchmark/{__init__,contracts}.py benchmark/scene/{__init__,cameras}.py \
        benchmark/io/{__init__,image_storage}.py benchmark/config/gsmini_evaluation_lengths.json
fi
cd "$dst"
sha256sum worker.tar.zst requirements.txt extras.tar > SHA256SUMS
cat SHA256SUMS
