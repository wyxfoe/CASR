#!/usr/bin/env bash
# Single-device renderer for the separately authorized workstation. No task is issued here.
set -euo pipefail
umask 077
ulimit -c 0
: "${CASR_RUN:?}" "${CASR_BASE:?}" "${CASR_GPU_UUID:?}" "${CASR_GIT_REVISION:?}" "${CASR_PACKAGE_SHA256:?}"
: "${CASR_KIT51_ENV:?}" "${CASR_KIT51_SHA256:?}" "${CASR_PRIOR_LOCK:?}"
name=$1
run=$CASR_RUN
gpu=$CASR_GPU_UUID
# Scratch may be on tmpfs. Always lock the *existing* machine-wide
# workstation directory, never a second lock namespace in scratch.
shared="${CASR_LOCK_ROOT:?}"
[[ "${CASR_DIRECT_TEMPORAL:-}" == 1 && "$shared" == /*/campaign_locks && -d "$shared" ]]
[[ "$(realpath "$shared")" == "$shared" ]]
slot="$run/control/leases/$name"
[[ $# == 1 && "$name" =~ ^[a-zA-Z0-9_]+$ && "${run##*/}" =~ ^table3_direct_temporal_[0-9]{8}_[0-9]{6}$ ]]
[[ "$gpu" =~ ^GPU-[0-9a-f-]+$ && "$(pwd -P)" == "$run/src/$CASR_GIT_REVISION" ]]
[[ "$CASR_GIT_REVISION" =~ ^[a-f0-9]{40}$ && "$CASR_PACKAGE_SHA256" =~ ^[a-f0-9]{64}$ ]]
[[ "$CASR_KIT51_SHA256" =~ ^[a-f0-9]{64}$ && "$CASR_KIT51_ENV" == /*/env.sh ]]
[[ "$CASR_PRIOR_LOCK" == "$(dirname "$shared")/"*/orchestrator/isaac.lock && -f "$CASR_PRIOR_LOCK" ]]
[[ "$gpu" == "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" ]]
[[ -S "$run/$name.sock" && -f "$shared/$(hostname)_$gpu.lock" && -f "$shared/$(hostname)_isaac.lock" ]]
mkdir -p "$run/control/"{leases,locks}
exec 6>>"$run/control/locks/$name.lock"
flock -n 6 || exit 77
exec 9>>"$shared/$(hostname)_$gpu.lock"
flock -n 9 || exit 77
mkdir "$slot"
export CASR_LEASE="$slot"
echo "$$" > "$slot/lease_pid"
date -Is > "$slot/started"
echo "$CASR_GIT_REVISION $CASR_PACKAGE_SHA256 $gpu" > "$slot/identity"
finish() {
    rc=$?
    date -Is > "$slot/finished"
    echo "$rc" > "$slot/exitcode.tmp"
    mv "$slot/exitcode.tmp" "$slot/exitcode"
}
trap finish EXIT
echo "$CASR_PACKAGE_SHA256  source.sha256" | sha256sum -c -
sha256sum --quiet -c source.sha256
nvidia-smi -i "$gpu" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits > "$slot/clients"
while IFS=, read -r pid mb; do
    [[ -n "$pid" ]] || continue
    app=$(ps -p "$pid" -o comm=)
    [[ "$app" == mpv || "$app" == ToDesk_Session ]] && [[ "$mb" -lt 1200 ]] || exit 78
done < "$slot/clients"
nvidia-smi -i "$gpu" --query-gpu=uuid,name,memory.free,utilization.gpu,driver_version --format=csv > "$slot/gpu"
[[ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 26000 ]] || exit 79
[[ $(df -P -k "$run"|awk 'NR==2{print $4}') -gt $((16*1024*1024)) ]] || exit 80
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX DISPLAY WAYLAND_DISPLAY
unset VK_ADD_IMPLICIT_LAYER_PATH VK_DRIVER_FILES VK_LAYER_PATH VK_INSTANCE_LAYERS
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PATH=/usr/local/bin:/usr/bin:/bin
export XDG_DATA_DIRS="/usr/local/share:/usr/share"
export TMPDIR="$run/tmp/$name" HOME="$run/tmp/kit/home"
export XDG_CACHE_HOME="$run/tmp/kit" XDG_CONFIG_HOME="$run/tmp/kit/config" XDG_DATA_HOME="$run/tmp/kit/data"
export XDG_STATE_HOME="$run/tmp/kit/state" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
mkdir -p "$TMPDIR" "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
cd_env="$(dirname "$CASR_KIT51_ENV")"
echo "$CASR_KIT51_SHA256  $cd_env/files.sha256" | sha256sum -c -
(cd "$cd_env"; sha256sum --quiet -c files.sha256)
source "$CASR_KIT51_ENV"
cp "$cd_env/files.sha256" "$slot/kit.sha256"
cmd=(bash scripts/casr_direct_temporal/sim/sim.sh recog07 "$run/$name.sock" "$run/queue_$name")
printf '%q ' "${cmd[@]}" > "$slot/command"
echo "START $name $(date -Is)"
"${cmd[@]}" &
pid=$!
echo "$pid" > "$slot/pid"
(
    while kill -0 "$pid" 2>/dev/null; do
        date +%s > "$slot/heartbeat.tmp"
        mv "$slot/heartbeat.tmp" "$slot/heartbeat"
        nvidia-smi -i "$gpu" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >>"$slot/usage.csv" || true
        sleep 15
    done
) 6>&- 9>&- &
meter=$!
rc=0
wait "$pid" || rc=$?
kill "$meter" 2>/dev/null || true
wait "$meter" 2>/dev/null || true
echo "EXIT $name $rc $(date -Is)"
exit "$rc"
