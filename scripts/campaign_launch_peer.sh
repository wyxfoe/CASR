#!/usr/bin/env bash
# One job per process. Simulation uses the already installed Kit and Lab overlay.
set -euo pipefail
umask 077
side=$1 run=$2 job=$3 attempt=$4 revision=$5 archive=$6 uuid=$7 spec=$8
candidate=$9
base=$PWD
[[ "$run" =~ ^uni_[0-9]{8}_[0-9]{6}$ && "$job" =~ ^(a_parallel|a_query|a_hybrid|b_s2|b_s3)$ ]]
[[ "$attempt" =~ ^[0-9]{2}$ && "$revision" =~ ^[0-9a-f]{40}$ && "$archive" =~ ^[0-9a-f]{64}$ ]]
[[ "$spec" =~ ^[0-9a-f]{64}$ && "$uuid" =~ ^GPU-[a-f0-9-]{36}$ && "$candidate" =~ ^[0-9]{2}$ ]]
case "$side" in
train) [[ "$job" == b_s[23] ]]; key=train_$job ;;
model) key=$job ;;
sim) [[ "${10:-}" == --accept-nvidia-eula ]]; key=$job ;;
*) exit 2 ;;
esac
work=$base/$run
src=$work/sources/$archive
dest=$work/jobs/$key/$attempt
[[ -f "$src/ready" && "$(cat "$src/ready")" == "$revision" ]]
cd "$src"
sha256sum --quiet -c files.sha256
cd "$base"
echo "$spec  $dest/job.json" | sha256sum --quiet -c -
# Serialize attempts for a key before checking for prior sealed records.
locks=$base/campaign_locks
mkdir -p "$locks"
exec 7>"$locks/${run}_$key.lock"
flock -n 7
for prev in "$work/jobs/$key"/*; do
    if [[ -e "$prev/train/policy.pt" || -s "$prev/inputs/inputs.json" || -s "$prev/sim/complete.json" ]]; then
        echo "a model or trial already exists at $prev" >&2
        exit 3
    fi
    if compgen -G "$prev/sim/*/result.json" > /dev/null; then
        echo "partial run, reconcile sealed episodes before any recovery" >&2
        exit 3
    fi
done
mkdir "$dest/meta"
meta=$dest/meta
stamp() { date -u +'%FT%TZ'; }
trap 'rc=$?; stamp > "$meta/ended"; echo "$rc" > "$meta/exit_code"; exit "$rc"' EXIT
echo "$$" > "$meta/wrapper.pid"
stamp > "$meta/started"
echo "$revision $archive $uuid $spec $side $attempt" > "$meta/identity"
host=$(hostname)
exec 8>"$locks/${host}_$uuid.lock"
flock -n 8
if [[ "$side" == sim ]]; then
    exec 9>"$locks/${host}_isaac.lock"
    flock -n 9
fi
nvidia-smi -i "$uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits > "$meta/gpu"
nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader > "$meta/compute"
[[ ! -s "$meta/compute" ]]
awk -F, 'NR==1 && $3+0<1024 && $4+0<10 {ok=1} END {exit !(NR==1 && ok)}' "$meta/gpu"
export CASR_GIT_REVISION="$revision" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$dest/tmp"
mkdir "$TMPDIR"
if [[ "$side" != sim ]]; then
    source casr_offline_env.sh
    export PYTHONPATH="$src" CUDA_VISIBLE_DEVICES="$uuid"
    py=$(command -v python)
    if [[ "$side" == train ]]; then
        schema=${job#b_}
        schema=${schema^^}
        runargs=("$src/scripts/uni_state_train.py" --root "$base/unidev01" --out "$dest/train" --schema "$schema")
    else
        runargs=("$src/scripts/uni_eval_worker.py" --root "$base/unidev01" --job "$dest/job.json"
                 --out "$dest/inputs" --archive "$archive")
        if [[ "$job" == b_s[23] ]]; then
            ck=$work/jobs/train_$job/$candidate
            [[ "$(cat "$ck/meta/exit_code")" == 0 && -s "$ck/train/completed.json" ]]
            runargs+=(--candidate "$ck/train")
        fi
    fi
    logfile=$meta/$side.log
else
    sim=$base/isaac-sim-5.1.0
    unit=$base/uni51
    out=$dest/sim
    mkdir "$out"
    echo "$archive" > "$out/source.sha256"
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
    export PYTHONPATH="$src/scripts:$src:$unit/UniVTAC:$pkg/tacex:$pkg/tacex_assets:$pkg/tacex_uipc:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$unit/bridge:$bundled:$st:$PYTHONPATH"
    lib="$st/uipc/modules/Release/bin"
    for d in "$bundled"/nvidia/*/lib; do lib="$lib:$d"; done
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$lib:$bundled/cusparselt/lib"
    export LD_PRELOAD="$base/sim51/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    ulimit -c 0
    cd "$unit/UniVTAC"
    # Isaac's single physical GPU uses its original numeric ordinal, verified before exec.
    export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0
    runargs=("$src/scripts/uni_eval_sim.py" --out "$out" --job "$dest/job.json" --headless --device cuda:0
             --kit_args "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false")
    logfile=$out/sim.log
fi
cmd=("$py" -u "${runargs[@]}")
printf '%q ' "${cmd[@]}" > "$meta/command.txt"
if [[ "$side" == sim ]]; then cp "$meta/command.txt" "$out/command.txt"; fi
echo "START $host $side $job $attempt $uuid" >&2
rc=0
"$py" "$src/scripts/campaign_launch_exec.py" "$meta/process.json" "$uuid" "${cmd[@]}" > "$logfile" 2>&1 || rc=$?
echo "$rc" > "$meta/python.rc"
if [[ "$side" == sim ]]; then echo "$rc" > "$out/exit_code"; fi
tail -n 8 "$logfile" | cut -c 1-220 >&2
(( rc == 0 )) || exit "$rc"
case "$side" in
train) test -s "$dest/train/completed.json" ;;
model) test -s "$dest/inputs/inputs.json" ;;
sim) test -s "$out/complete.json" ;;
esac
echo "END $host $side $job $attempt" >&2
