#!/usr/bin/env bash
# Transfer only the pinned project dependencies and experiment artifacts using an existing SSH master.
set -euo pipefail
umask 077
root="$(realpath "${1:?local development root}")"
host="${2:?worker login}"
socket="${3:?SSH control socket}"
target="${4:?absolute project path}"
op="${5:?install / replay / pilot / status / retrieve / preflight / efficiency}"
name="${6:?new evaluation name}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$name" =~ ^[a-z0-9_]+$ && "$target" =~ ^/home/[a-z0-9_]+/casr_[a-z0-9_]+$ ]]
shift 6
cd "$(dirname "$0")/.."
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40 -S "$socket")
transfer=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
remote() { "${conn[@]}" "$host" "umask 077; cd $target || exit 1; $1"; }
if [[ "$op" == "status" ]]; then
    remote "if [ -f $name.log ]; then grep -E '^TRIAL|^\\[RESULT\\]' $name.log | tail -n 26; fi"
    remote 'for path in sim51/.ready worker/.ready TacMind/UPSTREAM isaac-sim-5.1.0/.ready; do if test -f "$path"; then echo "OK $path"; fi; done; ps -u "$(id -u)" -o comm,etime,%cpu | grep -E "unzip|zstd|tar|rsync|python|sha256sum" | tail -10'
    remote "nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv; df -h .; du -sh stage/ 2>/dev/null || true; for p in $name/*.log $name.log; do if [ -f \"\$p\" ]; then echo \"\$p\"; tail -n 8 \"\$p\" | cut -c -220; fi; done"
    exit
fi
if [[ "$op" == "retrieve" ]]; then
    "${transfer[@]}" "$host:$target/$name/" "$root/l20/$name/"
    exit
fi
[[ "$op" == install || "$op" == replay || "$op" == pilot || "$op" == preview ||
   "$op" == preflight || "$op" == efficiency || "$op" == prepare || "$op" == upload || "$op" == singleton ]]
if [[ "$op" == install || "$op" == replay || "$op" == pilot || "$op" == preview ]]; then
    [[ "${1:-}" == "--accept-nvidia-eula" ]] || exit 2
    shift
fi
selection=""
if [[ "$op" == singleton ]]; then
    selection=" --trace recog/07"
fi
if [[ "$op" == pilot || "$op" == preview || "$op" == replay ]]; then
    for arg in "$@"; do
        case "$arg" in
            --look|lighting_warm|lighting_cool|lighting_fluorescent|lighting_night|camera_left|camera_right|camera_high|camera_low|camera_far_110|camera_far_120|scale_085|scale_090) selection+=" $arg" ;;
            --tasks|--modes|--trace|--scene|900[0-4]|precision/04|dynamic/00|recog/03|recog/07|expert|vision|query|hybrid|parallel|act_tactile) selection+=" $arg" ;;
            *) exit 2 ;;
        esac
    done
else
    [[ $# == 0 ]] || exit 2
fi
"${conn[@]}" "$host" "umask 077; mkdir -p $target/stage $target/tmp $target/runtime; cd $target; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv"
dst="$root/l20_bundle"
mkdir -p "$dst"
if [[ -d "$root/cuda_core12/cuda/core" ]]; then
    "${transfer[@]}" --exclude=__pycache__ "$root/cuda_core12/" "$host:$target/cuda_core12/"
fi
if [[ "$op" == install || "$op" == prepare ]]; then
    remote 'vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|driverInfo"; command -v unzip; df -h .'
    zip="isaac-sim-standalone-5.1.0-linux-x86_64.zip"
    [[ "$(stat -c '%s' "$root/downloads/$zip")" == 8768419777 ]]
    if [[ ! -f "$dst/base.tar.zst" ]]; then
        prefix="$root/portable311"
        if [[ ! -x "$prefix/bin/python" ]]; then
            # Reuse the exact cached interpreter builds backing this venv, excluding pip packages.
            basepy="$(dirname "$(dirname "$(realpath "$root/sim51/bin/python")")")"
            conda list -p "$basepy" --explicit --md5 > "$root/interpreter.explicit"
            conda create --yes --offline --no-default-packages --prefix "$prefix" --file "$root/interpreter.explicit"
        fi
        "$root/worker126/bin/conda-pack" -p "$prefix" --format tar -o "$root/portable311.tar"
        zstd -3 -T6 "$root/portable311.tar" -o "$dst/base.tar.zst.pending"
        mv "$dst/base.tar.zst.pending" "$dst/base.tar.zst"
    fi
    if [[ ! -f "$dst/packages.tar.zst" ]]; then
        tar -C "$root/sim51" --exclude='__pycache__' --exclude='__editable__*' --exclude='*.pyc' \
          -cf - lib/python3.11/site-packages | zstd -3 -T6 > "$dst/packages.tar.zst.pending"
        mv "$dst/packages.tar.zst.pending" "$dst/packages.tar.zst"
    fi
    if [[ ! -f "$dst/benchmark.tar.zst" ]]; then
        git -C "$root/TacMind" rev-parse HEAD > "$dst/UPSTREAM"
        tar --exclude=.git --exclude=__pycache__ --exclude=_isaac_sim --exclude='*.pyc' \
            -C "$root/TacMind" -cf - benchmark policy assets third_party LICENSE pyproject.toml \
            | zstd -3 -T6 > "$dst/benchmark.tar.zst.pending"
        mv "$dst/benchmark.tar.zst.pending" "$dst/benchmark.tar.zst"
    fi
    (cd "$dst" && sha256sum base.tar.zst packages.tar.zst benchmark.tar.zst UPSTREAM > SHA256SUMS)
    (cd "$root/downloads" && sha256sum "$zip") >> "$dst/SHA256SUMS"
    "${transfer[@]}" "$root/downloads/$zip" "$dst/" "$host:$target/stage/"
    remote 'set -eu; (cd stage && sha256sum -c SHA256SUMS); if [ ! -e sim51/.ready ]; then
        mkdir -p sim51; tar -I zstd -xf stage/base.tar.zst -C sim51
        sim51/bin/python sim51/bin/conda-unpack
        tar -I zstd -xf stage/packages.tar.zst -C sim51
        touch sim51/.ready
    fi
    if [ ! -e isaac-sim-5.1.0/.ready ]; then
        mkdir -p isaac-sim-5.1.0
        unzip -oq stage/isaac-sim-standalone-5.1.0-linux-x86_64.zip -d isaac-sim-5.1.0
        (cd isaac-sim-5.1.0 && HOME="$PWD/.." ./post_install.sh)
        touch isaac-sim-5.1.0/.ready
    fi
    if [ ! -e TacMind/UPSTREAM ]; then
        mkdir -p TacMind; tar -I zstd -xf stage/benchmark.tar.zst -C TacMind
        ln -s "$PWD/isaac-sim-5.1.0" TacMind/third_party/IsaacLab/_isaac_sim
        cp stage/UPSTREAM TacMind/
    fi
    sim51/bin/python -c "import torch, warp, curobo, hdf5plugin; print(torch.__version__,torch.cuda.get_device_name(0),warp.__version__)"'
    for task in precision/04 dynamic/00; do
        sub="$root/hdf5/$task"
        "${transfer[@]}" "$sub/verified.json" "$sub/collection.json" "$host:$target/hdf5/$task/"
        file="precision4_seed20000.hdf5"
        if [[ "$task" == dynamic/00 ]]; then file="dynamic0_seed1200000.hdf5"; fi
        "${transfer[@]}" "$sub/episodes/$file" "$host:$target/hdf5/$task/episodes/"
    done
    if [[ "$op" == prepare ]]; then exit; fi
    op=replay
fi
if [[ "$op" == upload || "$op" == preflight || "$op" == efficiency || "$selection" == *recog* ]]; then
    for task in recog/03 recog/07; do
        sub="$root/hdf5/$task"
        list="$root/l20_bundle/${task/\//}_selected.txt"
        "${transfer[@]}" "$sub/verified.json" "$sub/collection.json" "$host:$target/hdf5/$task/"
        "${CASR_TRAIN_PYTHON:-$HOME/miniforge3/envs/lfpilot/bin/python}" -B scripts/tacmind_rollout.py "$sub" "$task" > "$list"
        "${transfer[@]}" --files-from="$list" "$sub/" "$host:$target/hdf5/$task/"
        "${transfer[@]}" "$root/policy/caps01/$task/" "$host:$target/policy/caps01/$task/"
        "${transfer[@]}" "$root/policy/act01/$task/act_tactile_s0" "$host:$target/policy/act01/$task/"
        "${transfer[@]}" "$root/cache_v1/$task/" "$host:$target/cache_v1/$task/"
    done
fi
if [[ "$op" != replay && "$selection" != *" --trace"* && "$selection" != *" --look "* ]]; then
    for task in precision/04 dynamic/00; do
        sub="$root/hdf5/$task"
        list="$root/l20_bundle/${task/\//}_selected.txt"
        "${transfer[@]}" "$sub/verified.json" "$sub/collection.json" "$host:$target/hdf5/$task/"
        "${CASR_TRAIN_PYTHON:-$HOME/miniforge3/envs/lfpilot/bin/python}" -B scripts/tacmind_rollout.py "$sub" "$task" > "$list"
        "${transfer[@]}" --files-from="$list" "$sub/" "$host:$target/hdf5/$task/"
    done
    "${transfer[@]}" "$root/offline/" "$host:$target/offline/"
    "${transfer[@]}" "$root/policy/pilot01" "$host:$target/policy/"
    if [[ "$selection" == *" act_tactile"* ]]; then
        for task in precision/04 dynamic/00; do
            "${transfer[@]}" "$root/policy/act01/$task/act_tactile_s0" "$host:$target/policy/act01/$task/"
        done
    fi
    "${transfer[@]}" "$root/cache_v1/precision" "$root/cache_v1/dynamic" "$host:$target/cache_v1/"
    video="${TACLOOP_JEPA_DIR:-$HOME/Workspace/model/models--facebook--vjepa2-vitl-fpc32-256-diving48}"
    "${transfer[@]}" -L "$video/snapshots" "$host:$target/jepa/"
    remote 'set -eu; if [ ! -e worker/.ready ]; then
       (cd offline && sha256sum -c SHA256SUMS)
       mkdir -p worker extras
       tar -I zstd -xf offline/worker.tar.zst -C worker
       tar -xf offline/extras.tar -C extras
       worker/bin/python worker/bin/conda-unpack; touch worker/.ready
    fi'
    if [[ "$op" == upload ]]; then exit; fi
fi
# Pin scripts to content, including the current adapter while developing it.
src="$root/sources"
mkdir -p "$src"
tar --sort=name --mtime=@0 --exclude='__pycache__' --exclude='*.pyc' -cf "$src/$name.tar" scripts tacloop
hash="$(sha256sum "$src/$name.tar" | cut -d' ' -f1)"
echo "CASR source archive $hash revision $(git rev-parse HEAD)"
"${transfer[@]}" "$src/$name.tar" "$host:$target/sources/$hash.tar"
remote "set -eu; echo '$hash  sources/$hash.tar' | sha256sum -c -
if [ ! -f runtime/$hash/.ready ]; then
    mkdir -p runtime/$hash; tar -xf sources/$hash.tar -C runtime/$hash
    ln -s \"\$PWD/extras/roboverse_learn\" runtime/$hash/roboverse_learn
    ln -s \"\$PWD/extras/runs\" runtime/$hash/runs
    touch runtime/$hash/.ready
fi
export TMPDIR=\"\$PWD/tmp\" CUDA_HOME=/usr/local/cuda
if test -x sim51/bin/nvcc; then export CUDA_HOME=\"\$PWD/sim51\"; fi
export TACLOOP_JEPA_DIR=\"\$PWD/jepa\" CASR_WORKER_PYTHON=\"\$PWD/worker/bin/python\"
lab=\"\$PWD/TacMind/third_party/IsaacLab/source\"
export PYTHONPATH=\"\$lab/isaaclab:\$lab/isaaclab_assets:\$lab/isaaclab_tasks\"
if test -d cuda_core12/cuda/core; then export PYTHONPATH=\"\$PWD/cuda_core12:\$PYTHONPATH\"; fi
if test '$op' = singleton; then
    unset PYTHONPATH
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
    worker/bin/python -u runtime/$hash/scripts/check_tacmind_singleton.py --root \"\$PWD\" --out \"\$PWD/$name\"
    echo '$hash' > $name/source.sha256
elif test '$op' = preflight || test '$op' = efficiency; then
    unset PYTHONPATH
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
    worker/bin/python -u runtime/$hash/scripts/tacmind_worker.py --root \"\$PWD\" --$op --out \"\$PWD/$name\"
else
    test ! -e $name
    code=0
    bash runtime/$hash/scripts/run_tacmind_sim.sh \"\$PWD\" $name $op --accept-nvidia-eula$selection || code=\$?
    if test -d $name; then
        echo '$hash' > $name/source.sha256
        echo \"\$code\" > $name/launcher.exit
    fi
    exit \"\$code\"
fi"
