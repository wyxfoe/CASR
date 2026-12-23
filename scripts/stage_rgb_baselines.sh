#!/usr/bin/env bash
# Finite paired nominal ACT/DP development jobs. No formal splits or network on the GPU host.
set -euo pipefail
umask 077
root="$(realpath "${1:?root}")"
host="${2:?user@host}"; socket="${3:?control path}"; base="${4:?GPU experiment path}"
op="${5:?train or fetch}"; name="${6:?group}"; shift 6
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$base" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$name" =~ ^rgb[a-z0-9_]+$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$op" == train || "$op" == fetch ]]
cd "$(dirname "$0")/.."
conn=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
[[ $# -ge 1 && $# -le 6 ]]
for item in "$@"; do
    if [[ "$name" == rgbnative* ]]; then
        [[ "$item" =~ ^(act|diffusion):(weight_classification|hardness_classification|grasp_classify)$ ]]
    else
        [[ "$item" =~ ^(act|diffusion):(recog/0[37]|precision/04|dynamic/00)$ ]]
    fi
done
if [[ "$op" == fetch ]]; then
    for item in "$@"; do
        task="${item#*:}"; policy="${item%:*}"
        sub="policy/$name/$task/${policy}_s0"
        log="logs/${name}_${policy}_${task/\//}"
        "${conn[@]}" "$host" "cd $base; test -s $sub/completed.json && grep -qx 0 $log.rc"
        dest="$root/$sub"
        if [[ "$name" == rgbnative* ]]; then dest="$root/$name/$task/${policy}_s0"; fi
        "${copy[@]}" "$host:$base/$sub/" "$dest/"
        "${copy[@]}" "$host:$base/$log.log" "$host:$base/$log.rc" "$root/logs/"
        python3 -B - "$dest" "$root" "$task" "$policy" <<'PY'
from pathlib import Path
import hashlib,json,sys
p,root,task,pol=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4]
read=lambda f: json.loads(f.read_text())
stamp=read(p/"completed.json")
for key, digest in stamp["sha256"].items():
    h=hashlib.sha256()
    with (p/key).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    assert h.hexdigest()==digest
m=read(p/"manifest.json")
assert (stamp["steps"],m["task"],m["policy"],m["seed"])==(8000,task,pol,0)
if "/" in task:
    assert m["split_sha256"]==read(root/"hdf5"/task/"verified.json")["split_sha256"]
else:
    uni=task=="grasp_classify"
    spec=read(root/"data"/"isaac51"/task/"verified_16.json" if uni else root/task/"manifest.json")
    entries=spec["files"] if uni else read(root/task/"complete.json")
    assert m["split_sha256"]==hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    assert m["data"]=={k:v["sha256"] for k,v in entries.items()}
    ref=root/"unidev01"/"policy" if uni else root/"stage01"
    assert stamp["order_sha256"]==read(ref/task/"vision_s0"/"completed.json")["order"]
assert json.loads((p/"progress.jsonl").read_text().splitlines()[-1])["step"]==8000
print("VERIFIED",task,pol,m["params"],stamp["steps"],read(p/"eval_val.json"))
PY
    done
    exit
fi
rev="$(git rev-parse HEAD)"
mkdir -p "$root/sources"
file="$(mktemp "$root/sources/rgb.XXXXXXXX.tar")"
tar --sort=name --mtime=@0 --exclude='__pycache__' --exclude='*.pyc' -cf "$file" scripts tacloop
hash="$(sha256sum "$file" | cut -d' ' -f1)"
echo "code $hash git $rev"
"${copy[@]}" "$file" "$host:$base/sources/$hash.tar"
"${conn[@]}" "$host" "cd $base && umask 077 && bash -s -- $name $rev $hash $*" <<'REMOTE'
set -euo pipefail
name="$1"; rev="$2"; hash="$3"; shift 3
source casr_offline_env.sh
export CASR_GIT_REVISION="$rev" CASR_ARCHIVE="$hash"
src="$PWD/rgb_sources/$hash"
echo "$hash  sources/$hash.tar" | sha256sum -c -
if [[ ! -f "$src/ready" ]]; then
    mkdir -p "$src"
    tar -xf "sources/$hash.tar" -C "$src"
    touch "$src/ready"
fi
export TORCH_HOME="$base/cache/torch" PYTHONPATH="$src:$base/pi01/lerobot-src"
export PATH="$base/pi01/env/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
entry=train_rgb_baseline.py
if [[ "$name" == rgbnative* ]]; then entry=train_native_rgb.py; fi
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 < 1024 && $3+0 < 10 {print $1}')
(( ${#free[@]} >= $# )) || { echo "insufficient idle GPUs"; exit 2; }
i=0
for item in "$@"; do
    task="${item#*:}"; arm="${item%:*}"
    log="$base/logs/${name}_${arm}_${task/\//}"
    test ! -e "$log.log" && test ! -e "$log.rc" && test ! -e "$base/policy/$name/$task/${arm}_s0" || exit 2
    export CUDA_VISIBLE_DEVICES="${free[$i]}"
    echo "GPU $CUDA_VISIBLE_DEVICES $task $arm"
    nohup bash -c 'rc=0; log=$1; shift; "$@" || rc=$?; echo "$rc" > "$log.rc"; exit "$rc"' \
        bash "$log" python -u "$src/scripts/$entry" --root "$base" --out "$base/policy/$name" \
        --task "$task" --policy "$arm" > "$log.log" 2>&1 </dev/null &
    echo "$!" > "$log.pid"
    i=$((i+1))
done
REMOTE
