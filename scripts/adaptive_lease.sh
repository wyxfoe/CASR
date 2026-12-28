#!/usr/bin/env bash
# Run one authorized payload under a nonblocking per-UUID or per-CPU-shard lock.
set -euo pipefail
umask 077
: "${CASR_RUN:?}" "${CASR_GIT_REVISION:?}" "${CASR_PACKAGE_SHA256:?}" "${CASR_BASE:?}"
R="$CASR_RUN"
C="$(pwd -P)"
H="$CASR_BASE"
[[ "$CASR_PACKAGE_SHA256" =~ ^[0-9a-f]{64}$ && "$CASR_GIT_REVISION" =~ ^[0-9a-f]{40}$ ]]
key=$1
device=$2
shift 2
[[ "$key" =~ ^[a-zA-Z0-9_-]+$ && "$C" == "$R/src/$CASR_GIT_REVISION" ]]
d="$R/control/leases/$key"
mkdir -p "$R/control/leases" "$R/control/locks" "$H/campaign_locks"
exec 8>>"$R/control/locks/$key.lock"
flock -n 8 || exit 77
if [[ "$device" != cpu ]]; then
    [[ "$device" =~ ^GPU-[0-9a-f-]+$ ]]
    exec 9>>"$H/campaign_locks/$(hostname)_$device.lock"
    flock -n 9 || exit 77
    live=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$live" ]] || exit 78
    [[ $(nvidia-smi -i "$device" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1000 ]] || exit 79
    export CUDA_VISIBLE_DEVICES="$device"
else
    export CUDA_VISIBLE_DEVICES=""
fi
mkdir "$d"
echo "$$" > "$d/lease_pid"
date -Is >"$d/started"
echo "$CASR_GIT_REVISION $CASR_PACKAGE_SHA256 $device" > "$d/identity"
printf '%q ' "$@" > "$d/command"
printf '\n' >> "$d/command"
finish() {
    rc=$?
    date -Is > "$d/finished"
    echo "$rc" > "$d/exitcode.tmp"
    mv "$d/exitcode.tmp" "$d/exitcode"
}
trap finish EXIT
echo "$CASR_PACKAGE_SHA256  source.sha256" | sha256sum -c -
sha256sum --quiet -c source.sha256
export PYTHONPATH="$C/scripts:$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_INDEX=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export TACLOOP_JEPA_DIR="$H/jepa" PATH="$H/worker/bin:$PATH" CASR_GPU_UUID="$device"
export TMPDIR="$R/tmp/$key" XDG_CACHE_HOME="$R/tmp/xdg/$key"
export HDF5_PLUGIN_PATH="$H/worker/lib/python3.10/site-packages/hdf5plugin/plugins"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
if [[ "$H" == /data/wyx/* ]]; then
    export HOME="$H/home" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
fi
if [[ "$device" != cpu ]]; then
    nvidia-smi -i "$device" --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv > "$d/gpu"
fi
export CASR_LEASE="$d"
echo "START $key $(date -Is)"
"$@" &
pid=$!
echo "$pid" > "$d/pid"
(
    while kill -0 "$pid" 2>/dev/null; do
        date +%s > "$d/heartbeat.tmp"
        mv "$d/heartbeat.tmp" "$d/heartbeat"
        if [[ "$device" != cpu ]]; then
            nvidia-smi -i "$device" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >> "$d/usage.csv" || true
        fi
        sleep 15
    done
) 8>&- 9>&- &
meter=$!
rc=0
wait "$pid" || rc=$?
kill "$meter" 2>/dev/null || true
wait "$meter" 2>/dev/null || true
echo "EXIT $key $rc $(date -Is)"
exit "$rc"
