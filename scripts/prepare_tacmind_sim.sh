#!/usr/bin/env bash
# Local isolated Python 3.11, official TacMind checkout, and a pre-downloaded standalone 5.1 ZIP.
set -euo pipefail
base="$(realpath "${1:?development root}")"
uv="$(realpath "${2:?uv executable}")"
sim="$base/isaac-sim-5.1.0"
dist="$base/downloads/isaac-sim-standalone-5.1.0-linux-x86_64.zip"
py="$base/sim51/bin/python"
cd "$base/TacMind"
lab="$PWD/third_party/IsaacLab"
[[ "$(git rev-parse HEAD)" == c32136505ccd13ff919e7bb9623d27617e1466b2 ]]
[[ "$(git -C "$lab" rev-parse HEAD)" == b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8 ]]
[[ "$(git -C third_party/curobo rev-parse HEAD)" == 78fd485fa82d9b9a063fb4985e371814587e666a ]]
export UV_HTTP_TIMEOUT=220 UV_CONCURRENT_DOWNLOADS=6
"$uv" pip install --python "$py" --torch-backend=cu128 "torch==2.10.0+cu128" "torchvision==0.25.0+cu128" \
    -r benchmark/config/simulation.txt -e . -e "$lab/source/isaaclab" -e "$lab/source/isaaclab_assets" \
    -e "$lab/source/isaaclab_tasks" "setuptools==80.9.0" toml
if [[ ! -f "$sim/.casr-ready" ]]; then
    [[ "$(stat -c %s "$dist")" == 8768419777 ]]
    mkdir "$sim"
    unzip -q "$dist" -d "$sim"
    (cd "$sim" && ./post_install.sh)
    touch "$sim/.casr-ready"
fi
if [[ ! -e "$lab/_isaac_sim" ]]; then ln -s "$sim" "$lab/_isaac_sim"; fi
[[ "$(realpath "$lab/_isaac_sim")" == "$sim" ]]
export CUDA_HOME="${CUDA_HOME:?provide CUDA 12.8 root}" PATH="$base/sim51/bin:$CUDA_HOME/bin:$PATH"
set +u
source "$sim/setup_conda_env.sh"
set -u
cd "$base/TacMind"
"$py" -m benchmark.tools.curobo_patch --source third_party/curobo
"$uv" pip install --python "$py" --no-build-isolation -c benchmark/config/simulation.txt ./third_party/curobo
"$uv" pip check --python "$py"
"$uv" pip freeze --python "$py" > "$base/sim51.freeze.txt"
"$py" -c 'import curobo, torch, warp, isaaclab; print("installed", torch.__version__, warp.__version__)'
