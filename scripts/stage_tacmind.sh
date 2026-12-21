#!/usr/bin/env bash
# Use an existing authenticated OpenSSH master. No passwords or private keys are staged.
set -euo pipefail
umask 077
root="$(realpath "${1:?local development root}")"
host="${2:?worker host}"
socket="${3:?OpenSSH control path}"
dest="${4:?remote project root}"
mode="${5:?prepare/train/status/results/recog/recognize}"
run="${6:?unique run id}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$run" =~ ^[a-z0-9_]+$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
cd "$(dirname "$0")/.."
rev="$(git rev-parse HEAD)"
transport=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=360 -e "${transport[*]}")
case "$mode" in
    results)
        "${copy[@]}" "$host:$dest/policy/$run/" "$root/policy/$run/"
        "${copy[@]}" --include='*/' --include=sensor.npz --include=complete.json --exclude='*' \
            "$host:$dest/cache_v1/" "$root/cache_v1/"
        exit ;;
    prepare|train|recog|recognize)
        git diff --quiet HEAD -- scripts tacloop
        mkdir -p "$root/sources"
        git archive --format=tar --output="$root/sources/$rev.tar" HEAD scripts tacloop
        "${copy[@]}" "$root/sources/$rev.tar" "$host:$dest/sources/"
        if [[ "$mode" == recog ]]; then
            "${copy[@]}" --exclude=episodes/ --exclude=verified.json --exclude='*.part' \
                "$root/hdf5/recog" "$host:$dest/hdf5/"
        fi
        ;;
    status) ;;
    *) echo "unknown command"; exit 2 ;;
esac
# Execute the version from the immutable source archive, including the selected job recipe.
"${transport[@]}" "$host" "cd $dest && umask 077 && tar -xOf sources/$rev.tar scripts/run_tacmind_host.sh | bash -s -- $mode $rev $run"
