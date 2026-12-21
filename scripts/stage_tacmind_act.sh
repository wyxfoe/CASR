#!/usr/bin/env bash
# Reuse the offline worker built by pack_casr_offline.sh. Never fetch weights on the GPU host.
set -euo pipefail
umask 077
root="$(realpath "${1:?development root}")"
host="${2:?host}"
socket="${3:?SSH control path}"
base="${4:?offline project}"
mode="${5:?smoke or act}"
run="${6:?unique job ID}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$base" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$run" =~ ^[a-z0-9_]+$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$mode" == smoke || "$mode" == act ]]
cd "$(dirname "$0")/.."
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
rev="$(git rev-parse HEAD)"
release=c32136505ccd13ff919e7bb9623d27617e1466b2
weights=resnet18-f37072fd.pth
echo "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  $root/downloads/$weights" | sha256sum -c -
git -C "$root/TacMind" archive --format=tar --output="$root/sources/act_$release.tar" "$release" \
    policy/__init__.py policy/data.py policy/adapters policy/config.py policy/configs/act_tactile.json \
    policy/checkpoint.py policy/act_tactile benchmark/__init__.py benchmark/io benchmark/contracts.py
git archive --format=tar --output="$root/sources/$rev.tar" "$rev" scripts tacloop
"${copy[@]}" "$root/sources/$rev.tar" "$root/sources/act_$release.tar" "$host:$base/sources/"
"${copy[@]}" "$root/downloads/$weights" "$host:$base/cache/torch/hub/checkpoints/"
source_hash="$(sha256sum "$root/sources/act_$release.tar" | cut -d' ' -f1)"
exec "${conn[@]}" "$host" "cd $base && umask 077 && bash -s -- $mode $run $rev $release $source_hash" <<'REMOTE'
set -euo pipefail
mode="$1"; run="$2"; rev="$3"; release="$4"
source casr_offline_env.sh
export CASR_GIT_REVISION="$rev"
path="$base/act_source/$run"
mkdir -p "$base/act_source"
mkdir "$path"
echo "$5  sources/act_$release.tar" | sha256sum -c -
mkdir "$path/upstream"
tar -xf "sources/act_$release.tar" -C "$path/upstream"
echo "$release" > "$path/upstream/UPSTREAM"
tar -xf "sources/$rev.tar" -C "$path"
export PYTHONPATH="$path"
mapfile -t free < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 < 1024 && $3+0 < 10 {print $1}')
tasks=(precision/04 dynamic/00 recog/03 recog/07)
params=(--steps 8000 --seeds 0 1 2)
if [[ "$mode" == smoke ]]; then tasks=(precision/04); params=(--steps 10 --seeds 0); fi
(( ${#free[@]} >= ${#tasks[@]} )) || { echo "not enough free GPUs"; exit 2; }
pids=()
for task in "${tasks[@]}"; do
    name="${task/\//}"
    gpu="${free[${#pids[@]}]}"
    log="logs/${run}_${mode}_$name.log"
    [[ ! -e "$log" ]]
    echo "ACT Tactile, GPU $gpu, $task"
    CUDA_VISIBLE_DEVICES="$gpu" python -u "$path/scripts/train_tacmind_act.py" --root "$base" \
        --source "$path/upstream" --task "$task" --out "$base/policy/$run" "${params[@]}" > "$log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for log in logs/"${run}_${mode}_"*.log; do echo "$log"; tail -n 5 "$log"; done
exit "$rc"
REMOTE
