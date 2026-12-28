#!/usr/bin/env bash
# Private memory workspace within *this* lease only. The host mount table is unchanged.
set -euo pipefail
umask 077
real=$1
[[ "$real" =~ ^/[a-zA-Z0-9_./-]+/adaptive_[0-9]{8}_[0-9]{6}$ && "$(realpath "$real")" == "$real" ]]
[[ -f "$real/control/frozen.json" && -d "$real/control/leases" ]]
path="$real/analysis"
id=$(basename "$real")
[[ -d "$path" && ! -L "$path" && -z "$(ls -A "$path")" ]]
[[ "$(awk '/MemAvailable:/{print $2}' /proc/meminfo)" -gt 209715200 ]]
if [[ "$#" == 1 ]];then
    # No namespace operations on unrelated processes. Use a fresh private mount namespace.
    [[ "$(findmnt -n -o FSTYPE -T "$path")" == ext4 ]]
    CASR_PARENT_MOUNT=$(readlink /proc/self/ns/mnt)
    export CASR_PARENT_MOUNT
    exec unshare --mount --propagation private -- bash "$0" "$real" private
fi
[[ "$(readlink /proc/self/ns/mnt)" != "${CASR_PARENT_MOUNT:?}" && "$2" == private && "$(findmnt -n -o PROPAGATION -T "$path")" == private ]]
mount -t tmpfs -o size=54G,nodev,nosuid,mode=0700 "casr_$id" "$path"
run="$path/$id"
mkdir -p "$run"/{control/{leases,logs,locks,requests},train,src,cache,tmp,analysis}
echo "$$" > "$run/control/keeper.pid"
date -Is > "$run/control/started"
cat /proc/self/mountinfo |grep -F "$path " >"$run/control/private.mount"
while ! test -f "$run/control/STOP";do sleep 3;done
# All training receipts must have durable mirrors before STOP is issued.
umount "$path"
