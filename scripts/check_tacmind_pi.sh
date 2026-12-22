#!/usr/bin/env bash
# Re-read the original checkpoint on the isolated worker without copying the weights.
set -euo pipefail
umask 077
root="$(realpath "${1:?development root}")"
host="${2:?host}"; socket="${3:?control socket}"; dest="${4:?project}"
name="${5:?group}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ && "$name" =~ ^pi(01|12)dev$ ]]
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 \
    -S "$socket" "$host" "cd $dest && umask 077 && bash -s -- $name" <<'REMOTE' |
set -euo pipefail
cd "policy/$1"
for m in */*/pi05_s*/completed.json; do
    test -s "$m"
    dir="$(dirname "$m")"
    sha256sum "$dir/checkpoints/tacmind/run/8000/model.safetensors"
done
REMOTE
while read -r checksum file; do
    [[ "$checksum" =~ ^[a-f0-9]{64}$ && "$file" =~ ^(precision/04|dynamic/00|recog/0[37])/pi05_s[012]/checkpoints/tacmind/run/8000/model.safetensors$ ]]
    dir="$root/policy/$name/${file%/checkpoints/*}"
    test -s "$dir/completed.json"
    if [[ -e "$dir/weights.sha256" ]]; then
        [[ "$(cat "$dir/weights.sha256")" == "$checksum" ]]
    else
        echo "$checksum" > "$dir/weights.sha256"
    fi
    echo "${file%/checkpoints/*} verified on worker"
done
