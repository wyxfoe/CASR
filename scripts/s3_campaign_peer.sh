#!/usr/bin/env bash
# S3 specialization of campaign_launch_peer.sh, retaining the shared lock namespace. Simulation uses the already installed Kit and Lab overlay.
set -euo pipefail
umask 077
side=$1 run=$2 job=$3 attempt=$4 revision=$5 archive=$6 uuid=$7 spec=$8
candidate=$9
base=$PWD
[[ "$run" =~ ^uni_[0-9]{8}_[0-9]{6}$ && "$job" =~ ^(s3_parallel|s3_query|vision0|vision-rest|parallel|query)$ ]]
[[ "$attempt" =~ ^[0-9]{2}$ && "$revision" =~ ^[0-9a-f]{40}$ && "$archive" =~ ^[0-9a-f]{64}$ ]]
[[ "$spec" =~ ^[0-9a-f]{64}$ && "$uuid" =~ ^GPU-[a-f0-9-]{36}$ && "$candidate" =~ ^[0-9]{2}$ ]]
case "$side" in
train) [[ "$job" == s3_* ]]; key=train_$job ;;
probe) [[ "$job" != s3_* ]]; key=probe_$job ;;
model) [[ "$job" == s3_* ]]; key=$job ;;
sim) [[ "$job" == s3_* && "${10:-}" == --accept-nvidia-eula ]]; key=$job ;;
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
exec 7>>"$locks/${run}_$key.lock"
flock -n 7
if [[ "$side" == probe ]]; then
    exec 6>>"$locks/${run}_offline_set.lock"
    flock -n 6
fi
for prev in "$work/jobs/$key"/*; do
    if [[ -f "$prev/meta/process.json" ]]; then
        echo "an attempt entered the runtime, reconcile it before any recovery" >&2
        exit 3
    fi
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
stamp() { date -u +'%FT%T.%6NZ'; }
trap 'rc=$?; stamp > "$meta/ended"; echo "$rc" > "$meta/exit_code"; exit "$rc"' EXIT
echo "$$" > "$meta/wrapper.pid"
stamp > "$meta/started"
echo "$revision $archive $uuid $spec $side $attempt" > "$meta/identity"
host=$(hostname)
exec 8>>"$locks/${host}_$uuid.lock"
flock -n 8
if [[ "$side" == sim ]]; then
    exec 9>>"$locks/${host}_isaac.lock"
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
    export PYTHONPATH="$src/scripts:$src" CUDA_VISIBLE_DEVICES="$uuid"
    py=$(command -v python)
    if [[ "$side" == train ]]; then
        runargs=("$src/scripts/s3_train_run.py" --root "$base/unidev01" --out "$dest/train" --job "$dest/job.json")
    elif [[ "$side" == probe ]]; then
        prior=$base/uni_20261225_083247/jobs
        runargs=("$src/scripts/s3_probe_run.py" --root "$base/unidev01" --inputs "$prior/b_s3/01/inputs"
                 --out "$work/probe/records" --source-sha "$revision" --stage "$job")
        if [[ "$job" == vision* ]]; then
            ck=$prior/train_b_s3/01
            echo "51e4f60d40f0317d18b12b5e289c6a5e363b892f255c63e7eec1744d70142ea7  $ck/train/policy.pt" | sha256sum --quiet -c -
        else
            ck=$work/jobs/train_s3_$job/$candidate
            [[ -s "$ck/train/train_verified.json" ]]
            runargs+=(--job "$dest/job.json")
        fi
        [[ "$(cat "$ck/meta/exit_code")" == 0 && -s "$ck/train/completed.json" ]]
        runargs+=(--folder "$ck/train")
    else
        ck=$work/jobs/train_$job/$candidate
        [[ "$(cat "$ck/meta/exit_code")" == 0 && -s "$ck/train/train_verified.json" ]]
        runargs=("$src/scripts/s3_eval_worker.py" --root "$base/unidev01" --job "$dest/job.json"
                 --out "$dest/inputs" --archive "$archive" --candidate "$ck/train")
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
    runargs=("$src/scripts/s3_eval_sim.py" --out "$out" --job "$dest/job.json" --headless --device cuda:0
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
train) test -s "$dest/train/completed.json" && test -s "$dest/train/train_verified.json" || exit 4 ;;
probe) test -d "$work/probe/records" ;;
model) test -s "$dest/inputs/inputs.json" ;;
sim) test -s "$out/complete.json" ;;
esac
echo "END $host $side $job $attempt" >&2
