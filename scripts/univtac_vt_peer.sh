#!/usr/bin/env bash
# Explicit one-shot worker/check or simulator endpoint. Master supplies the device and joins FDs 3,4.
set -euo pipefail
umask 077
side=$1 run=$2 rev=$3 archive=$4 slot=$5
shift 5
base=$PWD
[[ $run =~ ^vt_baselines_[0-9]{8}_[0-9]{6}$ && $rev =~ ^[a-f0-9]{40}$ && $archive =~ ^[a-f0-9]{64}$ ]]
case "$side" in
    check|model) [[ $base == /data/wyx/* && "$slot" =~ ^[0-7]$ ]] ;;
    sim) [[ "$slot" == 0 && "$1" == --accept-nvidia-eula ]]; shift ;;
    *) exit 2 ;;
esac
(( $# >= 1 ))
root="$base/$run"
src="$root/sources/$archive"
dest="$root/uni"
echo "$archive  $src.tar" | sha256sum --quiet -c -
[[ $(cat "$src/revision") == "$rev" ]]
(cd "$src" && sha256sum --quiet -c FILES.sha256)
mkdir -p "$dest/logs" "$base/campaign_locks"
meta=$(mktemp -d "$dest/logs/${side}.XXXXXXXX")
trap 'rc=$?; date -u +%FT%T.%NZ > "$meta/ended"; echo "$rc" > "$meta/exit_code"; exit "$rc"' EXIT
echo "Evidence $meta" >&2
date -u +%FT%T.%NZ > "$meta/started"
printf '%q ' "$0" "$side" "$run" "$rev" "$archive" "$slot" "$@" > "$meta/peer.txt"
echo "$$" > "$meta/wrapper.pid"
uuid=$(nvidia-smi -i "$slot" --query-gpu=uuid --format=csv,noheader)
[[ $uuid =~ ^GPU-[a-f0-9-]+$ ]]
exec 8>>"$base/campaign_locks/$(hostname)_$uuid.lock"
flock -n 8 || exit 77
if [[ "$side" == sim ]]; then
    exec 9>>"$base/campaign_locks/$(hostname)_isaac.lock"
    flock -n 9 || exit 77
fi
nvidia-smi -i "$uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > "$meta/gpu"
nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader > "$meta/compute"
[[ ! -s "$meta/compute" ]]
awk -F, 'NR==1 && $3+0<1024 {ok=1} END {exit !(NR==1 && ok)}' "$meta/gpu"
export CASR_GIT_REVISION="$rev" CASR_ARCHIVE="$archive"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$side" != sim ]]; then
    source casr_offline_env.sh
    export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$src:$src/scripts:$base/pi01/lerobot-src"
    export PATH="$base/pi01/env/bin:$PATH" TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
    cmd=("$base/pi01/env/bin/python" -u "$src/scripts/univtac_vt_worker.py"
         --cache "$dest/cache" --models "$dest/models" --archive "$archive" --cases "$@")
    if [[ "$side" == check ]]; then cmd+=(--check); fi
else
    sim=$base/isaac-sim-5.1.0
    unit=$base/uni51
    export PATH="$unit/bin:$base/sim51/bin:/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" PYTHONPATH=""
    set +u
    source "$sim/setup_conda_env.sh"
    set -u
    lab="$unit/IsaacLab/source"
    pkg="$unit/UniVTAC/third_party/TacEx/source"
    st="$unit/site"
    bundled="$sim/exts/omni.isaac.ml_archive/pip_prebundle"
    export PYTHONPATH="$src/scripts:$src:$unit/UniVTAC:$pkg/tacex:$pkg/tacex_assets:$pkg/tacex_uipc:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$unit/bridge:$bundled:$st:$PYTHONPATH"
    lib="$st/uipc/modules/Release/bin"
    for d in "$bundled"/nvidia/*/lib; do lib="$lib:$d"; done
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$lib:$bundled/cusparselt/lib"
    export LD_PRELOAD="$base/sim51/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    ulimit -c 0
    cd "$unit/UniVTAC"
    export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
    cmd=("$base/sim51/bin/python" -u "$src/scripts/eval_univtac_vt.py"
         --out "$dest/sim" --archive "$archive" --cases "$@" --headless --device cuda:0
         --kit_args "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false")
fi
printf '%q ' "${cmd[@]}" > "$meta/command.txt"
rc=0
"${cmd[@]}" > "$meta/$side.log" 2>&1 || rc=$?
echo "$rc" > "$meta/python.rc"
tail -n 10 "$meta/$side.log" | cut -c 1-260 >&2
(( rc == 0 )) || exit "$rc"
if [[ "$side" == check ]]; then
    grep -q '^READY' "$meta/check.log"
else
    grep -q 'COMPLETE' "$meta/$side.log"
fi
