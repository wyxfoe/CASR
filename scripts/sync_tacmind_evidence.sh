#!/usr/bin/env bash
# Snapshot only a completed L20 run. Quarantine any incomplete local transfer.
set -euo pipefail
umask 077
root="$(realpath "${1:?root}")"
host="${2:?worker}"
socket="${3:?control}"
base="${4:?remote experiment root}"
shift 4
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$base" =~ ^/home/[a-z0-9_]+/casr_[a-z0-9_]+$ && $# -gt 0 ]]
sshargs=(ssh -T -S "$socket" -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45)
copy=(rsync -rt --mkpath --checksum --partial-dir=.rsync-partial --timeout=500 -e "${sshargs[*]}")
book="$root/l20_checks"
mkdir -p "$book/logs"
for name in "$@"; do
    [[ "$name" =~ ^[a-z0-9_]+$ ]]
    dst="$root/l20/$name"
    if [[ -s "$book/$name.sha256" ]] && (cd "$dst" && sha256sum --quiet -c "$book/$name.sha256"); then
        echo "Verified locally $name"
        continue
    fi
    tmp="$(mktemp "$book/$name.XXXXXXXX")"
    "${sshargs[@]}" "$host" "set -e; cd $base/$name; test -s complete.json; find . -type f -print0 | sort -z | xargs -0 sha256sum" > "$tmp"
    grep -q '  ./complete.json$' "$tmp"
    # --backup-dir preserves stale copies from interrupted reads, including unfinished ZIPs.
    "${copy[@]}" --backup --backup-dir="$book/superseded/${tmp##*/}" "$host:$base/$name/" "$dst/"
    (cd "$dst" && sha256sum --quiet -c "$tmp")
    if "${sshargs[@]}" "$host" "test -f $base/$name.log"; then
        "${copy[@]}" --ignore-existing "$host:$base/$name.log" "$book/logs/"
    fi
    if [[ -e "$book/$name.sha256" ]]; then
        cmp "$tmp" "$book/$name.sha256"
    else
        mv -n "$tmp" "$book/$name.sha256"
    fi
    echo "Verified $name $(wc -l < "$book/$name.sha256") files"
done
