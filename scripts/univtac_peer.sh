#!/usr/bin/env bash
# Isolated UniVTAC 5.1 endpoints. Protocol bytes travel only on FD 3 and 4.
set -euo pipefail
umask 077
side="$1"; op="$2"; name="$3"; hash="$4"
[[ "$name" =~ ^[a-z0-9_]+$ && "$hash" =~ ^[a-f0-9]{64}$ ]]
base="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$side" == model ]]; then
    source casr_offline_env.sh
    src="$base/unidev01/sources/$hash"
    export PYTHONPATH="$src"
    gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0<1024 && $3+0<10{print $1}' | sort -nr | sed -n '1p')"
    test -n "$gpu"
    export CUDA_VISIBLE_DEVICES="$gpu"
    args=()
    [[ "$op" != check ]] || args=(--check)
    echo "H200 model $gpu, archive $hash"
    if [[ "$op" == fm_native || "$op" == fm_physical_zero ]]; then
        exec python -u "$src/scripts/fm_boundary_worker.py" --root "$base/unidev01" \
            --out "$base/unidev01/fm_boundary_20261225/$name" --variant "${op#fm_}" --archive "$hash"
    fi
    if [[ "$op" == rgb ]]; then
        export TORCH_HOME="$base/cache/torch" PYTHONPATH="$src:$base/pi01/lerobot-src"
        exec "$base/pi01/env/bin/python" -u "$src/scripts/native_rgb_worker.py" \
            --root "$base" --task grasp_classify --group rgbnative01
    fi
    exec python -u "$src/scripts/univtac_worker.py" --root "$base/unidev01" "${args[@]}"
fi
[[ "$side" == sim ]]
unit="$base/uni51"
src="$unit/sources/$hash"
out="$unit/output/$name"
sim="$base/isaac-sim-5.1.0"
export TMPDIR="$base/tmp" CUDA_VISIBLE_DEVICES=0
export PATH="$unit/bin:$base/sim51/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" PYTHONPATH=""
py="$base/sim51/bin/python"
set +u
source "$sim/setup_conda_env.sh"
set -u
lab="$unit/IsaacLab/source"
pkg="$unit/UniVTAC/third_party/TacEx/source"
st="$unit/site"
bundled="$sim/exts/omni.isaac.ml_archive/pip_prebundle"
export PYTHONPATH="$src/scripts:$unit/UniVTAC:$pkg/tacex:$pkg/tacex_assets:$pkg/tacex_uipc:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$unit/bridge:$bundled:$st:$PYTHONPATH"
lib="$st/uipc/modules/Release/bin"
# Kit and its PyTorch extension must agree on nvJitLink / cuSPARSE. Keep
# toolkit 12.6 for compiling the extensions, use Kit's single runtime at launch.
for d in "$bundled"/nvidia/*/lib; do lib="$lib:$d"; done
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$lib:$bundled/cusparselt/lib"
export LD_PRELOAD="$base/sim51/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
ulimit -c 0
cd "$unit/UniVTAC"
if [[ "$op" == import ]]; then
    "$py" -B -c 'import torch,torchvision,torch_scatter,uipc,curobo,omegaconf,polyscope,cv2,transforms3d,h5py,wildmeshing,gymnasium,trimesh
print(torch.__version__,torch.version.cuda,uipc.__file__,curobo.__file__,cv2.__version__)
assert torch.__version__=="2.7.0+cu128" and torch.version.cuda=="12.8"
from curobo.curobolib import kinematics_fused_cu
from skimage.measure import marching_cubes
print(kinematics_fused_cu.__file__)'
    exit
fi
[[ "$5" == --accept-nvidia-eula ]]
export OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
gpu="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)"
(( gpu < 1400 )) || { echo "simulation device in use"; exit 2; }
mkdir -p "$unit/output"
mkdir "$out"
echo "$hash" > "$out/source.sha256"
common=(--headless --device cuda:0 --kit_args "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false")
case "$op" in
smoke)
    run=(scripts/smoke_isaac51.py --backend taxim --output-dir "$out" "${common[@]}")
    ;;
replay)
    run=(scripts/replay.py grasp_classify clean51 --seeds 13 83 "${common[@]}" --config-overrides
         "collect_settings.save_root_dir=$unit/replay" "replay_settings.save_root_dir=$out")
    ;;
fm_native|fm_physical_zero)
    run=("$src/scripts/eval_fm_boundary.py" --out "$out" --variant "${op#fm_}" "${common[@]}")
    ;;
control|rgb)
    run=("$src/scripts/eval_univtac.py" --out "$out" "${common[@]}")
    [[ "$op" != rgb ]] || run+=(--rgb)
    ;;
*) exit 2 ;;
esac
echo "SIM $name"
printf '%q ' "$py" -u "${run[@]}" > "$out/command.txt"
rc=0
"$py" -u "${run[@]}" > "$out/sim.log" 2>&1 || rc=$?
echo "$rc" > "$out/exit_code"
tail -n 15 "$out/sim.log" | cut -c1-300
(( rc==0 )) || exit "$rc"
case "$op" in
    smoke) grep 'PASS backend=taxim' "$out/sim.log" ;;
    replay) grep -E 'Final Result: [012]/2' "$out/sim.log"|tail -1 ;;
    control|rgb|fm_native|fm_physical_zero)
        test -s "$out/complete.json"
        # The progress display writes carriage returns immediately before RESULT.
        # Strip those at the log reader only. Never change the simulator output.
        tr '\r' '\n' < "$out/sim.log" | grep -E '^(RESULT|REUSED)'
        ;;
esac
echo "$op" > "$out/verified"
