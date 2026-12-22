#!/usr/bin/env bash
# Finite, matched re-training. Offline on H200. Only calibrated input features leave this machine.
set -euo pipefail
umask 077
path="$(realpath "${1:?development data}")"
host="${2:?worker}"; socket="${3:?SSH control socket}"; dest="${4:?project}"
op="${5:?fit, status or results}"; name="${6:?group}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$dest" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$name" =~ ^[a-z0-9_]+$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
cd "$(dirname "$0")/.."
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
case "$op" in
    status)
        exec "${conn[@]}" "$host" "cd $dest && nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv && find logs -name '${name}_content_*.log' -print -exec tail -n 3 {} \;" ;;
    results)
        exec "${copy[@]}" "$host:$dest/policy/$name/" "$path/$name/" ;;
    fit) ;;
    *) exit 2 ;;
esac
rev="$(git rev-parse HEAD)"
test -s "$path/memory_cache/complete.json"
archive="$path/content_$rev.bundle"
if ! test -e "$archive"; then git bundle create "$archive" HEAD; fi
hash="$(sha256sum "$archive" | cut -d' ' -f1)"
"${copy[@]}" "$archive" "$host:$dest/sources/"
"${copy[@]}" "$path/memory_cache/" "$host:$dest/slots/$name/"
exec "${conn[@]}" "$host" "cd $dest && umask 077 && bash -s -- $rev $name $hash" <<'REMOTE'
set -euo pipefail
rev="$1"; name="$2"
source casr_offline_env.sh
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0<1024 && $3+0<10 {print $1}')
(( ${#free[@]} >= 4 )) || { echo "too few free cards"; exit 2; }
src="$base/slots/$name/src"
blob="sources/content_$rev.bundle"
echo "$3  $blob" | sha256sum -c -
git clone --quiet "$blob" "$src"
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]]
ln -s "$base/extras/runs" "$src/runs"
ln -s "$base/extras/roboverse_learn" "$src/roboverse_learn"
export PYTHONPATH="$src"
pids=()
for view in full time_mean space_mean global_mean; do
    gpu="${free[${#pids[@]}]}"
    echo "Content $view GPU $gpu"
    log="logs/${name}_content_$view.log"
    [[ ! -f "$log" ]]
    CUDA_VISIBLE_DEVICES="$gpu" python -u "$src/scripts/casr_memory.py" fit --cache "$base/slots/$name" \
        --out "$base/policy/$name" --view "$view" > "$log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for log in logs/"${name}_content_"*.log; do echo "$log"; tail -n 8 "$log"; done
exit "$rc"
REMOTE
