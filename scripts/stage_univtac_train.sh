#!/usr/bin/env bash
# Train and verify a single pinned development split, on the offline H200 only.
set -euo pipefail
umask 077
root="$(realpath "${1:?local root}")"
host="${2:?login}"; sock="${3:?socket}"; base="${4:?project}"
op="${5:?prepare, train, status or fetch}"; tag="${6:?run}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$sock" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$base" =~ ^/data/wyx/[a-zA-Z0-9_]+$ && "$tag" =~ ^uni[a-z0-9_]+$ ]]
cd "$(dirname "$0")/.."
conn=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$sock")
copy=(rsync -rt --mkpath --partial-dir=.rsync-partial --ignore-existing --timeout=600 -e "${conn[*]}")
dest="$base/$tag"
if [[ "$op" == status ]]; then
    exec "${conn[@]}" "$host" "cd $dest && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; for file in logs/*.log; do echo \"\$file\"; tail -c 270 \"\$file\";done;ls logs"
elif [[ "$op" == fetch ]]; then
    "${copy[@]}" "$host:$dest/policy/" "$root/$tag/policy/"
    "${copy[@]}" "$host:$dest/logs/" "$root/$tag/logs/"
    "${copy[@]}" "$host:$dest/cache/" "$root/$tag/cache/"
    python3 -B - "$root/$tag" <<'PY'
from pathlib import Path
import json,sys,hashlib
root=Path(sys.argv[1])
read=lambda f:json.loads(f.read_text())
orders=set()
cache=root/"cache/grasp_classify/complete.json"
for name,h in read(cache)["files"].items():
    assert hashlib.sha256((cache.parent/name).read_bytes()).hexdigest()==h
for mode in ("vision","parallel","query","hybrid"):
    a=root/"policy/grasp_classify"/(mode+"_s0")
    stamp=read(a/"completed.json")
    assert (root/"logs"/(mode+".rc")).read_text().strip()=="0"
    for name,h in stamp["sha256"].items():
        assert hashlib.sha256((a/name).read_bytes()).hexdigest()==h
    cfg=read(a/"manifest.json")
    assert (cfg["config"]["mode"],cfg["config"]["seed"],cfg["config"]["action_offset"])==(mode,0,1)
    assert cfg["cache"]==hashlib.sha256(cache.read_bytes()).hexdigest()
    assert json.loads((a/"progress.jsonl").read_text().splitlines()[-1])["step"]==8000
    orders.add(stamp["order"])
    print("VERIFIED",mode,cfg["train"],cfg["val"],read(a/"eval_val.json")["native"]["joint"]["chunk"])
assert len(orders)==1
PY
    exit
fi
[[ "$op" == prepare || "$op" == train ]]
rev="$(git rev-parse HEAD)"
blob="$(mktemp "$root/source.XXXXXXXX.tar")"
tar --sort=name --mtime=@0 --exclude=__pycache__ --exclude='*.pyc' -cf "$blob" scripts tacloop
hash="$(sha256sum "$blob" | cut -d' ' -f1)"
echo "Revision $rev archive $hash"
"${copy[@]}" "$blob" "$host:$dest/sources/$hash.tar"
if [[ "$op" == prepare ]]; then
    directory="$root/data/isaac51/grasp_classify"
    test -s "$directory/verified_16.json"
    python3 -B - "$directory" <<'PY' | "${copy[@]}" --files-from=- "$root/data/" "$host:$dest/data/"
import sys,json,pathlib
d=pathlib.Path(sys.argv[1])
for row in json.loads((d/"verified_16.json").read_text())["files"].values():
    print(row["file"])
print("isaac51/grasp_classify/verified_16.json")
print("isaac51/grasp_classify/metadata.json")
PY
fi
"${conn[@]}" "$host" "cd $base && umask 077 && bash -s -- $tag $hash $rev $op" <<'REMOTE'
set -euo pipefail
source casr_offline_env.sh
dest="$base/$1"; src="$dest/sources/$2"
export CASR_GIT_REVISION="$3" PYTHONPATH="$src" PYTHONDONTWRITEBYTECODE=1
echo "$2  $src.tar" | sha256sum -c -
if [[ ! -e "$src/ready" ]]; then
    mkdir -p "$src" "$dest/logs"
    tar -xf "$src.tar" -C "$src"
    ln -s "$base/extras/roboverse_learn" "$src/roboverse_learn"
    ln -s "$base/extras/runs" "$src/runs"
    touch "$src/ready"
fi
if [[ "$4" == prepare ]]; then
    jobs=(cache)
else
    test -s "$dest/cache/grasp_classify/complete.json"
    jobs=(vision parallel query hybrid)
fi
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0<1024 && $3+0<10 {print $1}')
(( ${#free[@]} >= ${#jobs[@]} )) || { echo "insufficient idle GPUs"; exit 2; }
i=0
for name in "${jobs[@]}"; do
    flags=()
    if [[ "$name" == cache ]]; then
        test ! -e "$dest/cache/grasp_classify/complete.json" || continue
    else
        test ! -e "$dest/policy/grasp_classify/${name}_s0" || continue
        flags=(--mode "$name")
    fi
    log="$dest/logs/$name"
    if [[ -f "$log.log" ]]; then
        test -s "$log.rc" && ! grep -qx 0 "$log.rc" || exit 2
        suffix="$(date +%s)"
        mv -n "$log.log" "$log.$suffix.failed"
        mv -n "$log.rc" "$log.$suffix.status"
    fi
    export CUDA_VISIBLE_DEVICES="${free[$i]}"
    echo "GPU $CUDA_VISIBLE_DEVICES $name"
    nohup bash -c 'rc=0; f=$1; shift; "$@" || rc=$?; echo "$rc" > "$f.rc"; exit "$rc"' \
        bash "$log" python -u "$src/scripts/train_univtac.py" --root "$dest" "${flags[@]}" > "$log.log" 2>&1 </dev/null &
    echo "$!" > "$log.pid"
    i=$((i+1))
done
REMOTE
