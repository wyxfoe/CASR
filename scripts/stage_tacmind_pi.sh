#!/usr/bin/env bash
# Only package a verified local conversion. No network access from the training host.
set -euo pipefail
umask 077
root="$(realpath "${1:?local development directory}")"
host="${2:?training host}"
socket="${3:?SSH control socket}"
dest="${4:?private project root}"
env="$(realpath "${5:?isolated pinned OpenPI venv}")"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ && -d "$env/lib/python3.11/site-packages" ]]
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
release=c32136505ccd13ff919e7bb9623d27617e1466b2
cd "$root"
echo '2455b2ed303778f8bcd570caceae0b22c97908eaaf029dff868d9f237b495c00  downloads/lerobot-0cf8648.tar.gz
8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  pi05cache/big_vision/paligemma_tokenizer.model
b805edf528bcef5957cd637634a4861ea71a4afb1c16714907d26fc0c32270c5  weights/pi05_base_pytorch/model.safetensors' | sha256sum -c -
# Exclude the user working tree, caches, acquired datasets and credentials.
mkdir -p bundle_pi01
if [[ ! -f bundle_pi01/site.tar.zst ]]; then
    tar -C "$env" --exclude='__pycache__' --exclude='*.pyc' --exclude='direct_url.json' \
        -cf - lib/python3.11/site-packages | zstd -3 -T5 > bundle_pi01/site.tar.zst.pending
    mv bundle_pi01/site.tar.zst.pending bundle_pi01/site.tar.zst
fi
git -C TacMind archive --format=tar "$release" policy/openpi policy/configs/openpi.json \
    policy/adapters policy/__init__.py policy/data.py policy/config.py policy/checkpoint.py benchmark LICENSE \
    | zstd -3 -T3 > bundle_pi01/tacmind.tar.zst
printf '%s\n' "$release" > bundle_pi01/UPSTREAM
files=(l20_bundle/base.tar.zst bundle_pi01/site.tar.zst bundle_pi01/tacmind.tar.zst bundle_pi01/UPSTREAM
       weights/pi05_base_pytorch/model.safetensors weights/pi05_base_pytorch/config.json
       downloads/lerobot-0cf8648.tar.gz pi05cache/big_vision/paligemma_tokenizer.model)
sha256sum "${files[@]}" > bundle_pi01/SHA256SUMS
"${copy[@]}" -R "${files[@]}" bundle_pi01/SHA256SUMS "$host:$dest/pi01/"
exec "${conn[@]}" "$host" "cd $dest && umask 077 && bash -s" <<'REMOTE'
set -euo pipefail
source casr_offline_env.sh
cd pi01
sha256sum -c bundle_pi01/SHA256SUMS
if [[ ! -e .extracted ]]; then
    mkdir env TacMind lerobot-src
    tar -I zstd -xf l20_bundle/base.tar.zst -C env
    env/bin/python env/bin/conda-unpack
    tar -I zstd -xf bundle_pi01/site.tar.zst -C env
    tar -I zstd -xf bundle_pi01/tacmind.tar.zst -C TacMind
    tar -xzf downloads/lerobot-0cf8648.tar.gz --strip-components=1 --no-same-owner -C lerobot-src
    touch .extracted
fi
export PYTHONPATH="$PWD/TacMind:$PWD/TacMind/policy/openpi/src:$PWD/TacMind/policy/openpi/packages/openpi-client/src:$PWD/lerobot-src"
export JAX_PLATFORMS=cpu OPENPI_DATA_HOME="$PWD/pi05cache" CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled
env/bin/python -B - <<'PY'
import numpy as np
import av,h5py,hdf5plugin,torch,transformers
from openpi.training import data_loader
from openpi.models_pytorch import pi0_pytorch
from openpi.models.tokenizer import PaligemmaTokenizer
from policy.adapters.openpi import make_config
from safetensors import safe_open
assert transformers.__version__=="4.53.2"
print(torch.__version__,transformers.__version__,PaligemmaTokenizer(200).tokenize("test",np.zeros(9))[0][:4])
with safe_open("weights/pi05_base_pytorch/model.safetensors",framework="pt",device="cpu") as f:
    print(len(f.keys()),"mapped tensors")
PY
touch .ready
REMOTE
