#!/usr/bin/env bash
# Run one explicit job in an immutable release. Caller redirects stdout/stderr to a fresh log.
set -euo pipefail
umask 077
export TZ=Asia/Shanghai
: "${CASR_GIT_REVISION:?release}" "${CASR_GPU_UUID:?gpu UUID}" "${CASR_PACKAGE_SHA256:?source manifest}"
C="$(pwd -P)"
R="$(dirname "$(dirname "$C")")"
H="$(dirname "$R")"
[[ "$(basename "$R")" == recog07_s3_r4_l16_freeze_20261227 && "$C" == "$R/src/$CASR_GIT_REVISION" ]]
[[ "$CASR_GPU_UUID" =~ ^GPU-[0-9a-f-]+$ && "$CASR_GIT_REVISION" =~ ^[a-f0-9]{40}$ ]]
job="$1"
shift
[[ "$job" =~ ^[a-zA-Z0-9_-]+$ ]]
stamp="$R/control/leases/$job"
mkdir -p "$R/control/leases" "$H/campaign_locks"
exec 9>>"$H/campaign_locks/$(hostname)_$CASR_GPU_UUID.lock"
flock -n 9 || exit 77
mkdir "$stamp"
trap 'status=$?; date -Is > "$stamp/finished"; echo "$status" > "$stamp/exitcode"; exit "$status"' EXIT
date -Is > "$stamp/started"
printf 'host=%s\npid=%s\nkey=%s\noutput=%s\nrevision=%s\nuuid=%s\n' \
  "$(hostname)" "$$" "$job" "$R" "$CASR_GIT_REVISION" "$CASR_GPU_UUID" > "$stamp/meta"
printf '%q ' "$@" > "$stamp/command"
echo >> "$stamp/command"
nvidia-smi -i "$CASR_GPU_UUID" --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv |tee "$stamp/device"
nvidia-smi -i "$CASR_GPU_UUID" --query-compute-apps=pid --format=csv,noheader > "$stamp/pids_before"
[[ ! -s "$stamp/pids_before" ]] || exit 78
echo "$CASR_PACKAGE_SHA256  source.sha256" | sha256sum -c -
sha256sum --quiet -c source.sha256
export PYTHONPATH="$C/scripts:$C" CUDA_VISIBLE_DEVICES="$CASR_GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export TACLOOP_JEPA_DIR="$H/jepa"
mkdir -p "$R/tmp/$job" "$R/cache/$job"
export TMPDIR="$R/tmp/$job" XDG_CACHE_HOME="$R/cache/$job"
export HDF5_PLUGIN_PATH="$H/worker/lib/python3.10/site-packages/hdf5plugin/plugins"
if [[ "$H" == /data/wyx/* ]]; then
    export HOME="$H/home" PATH="$H/worker/bin:$PATH"
    export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
fi
echo "START $job $(date -Is) $(pwd -P)"
"$@" &
task=$!
echo "$task" > "$stamp/pid"
wait "$task"
echo "DONE $job $(date -Is)"
