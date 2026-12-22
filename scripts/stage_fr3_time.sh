#!/usr/bin/env bash
# Reuse the validated FR3 training and validation bank from the H20 looped control.
set -euo pipefail
umask 077
host="${1:?host}"; socket="${2:?SSH control socket}"; op="${3:?operation}"; name="${4:?job name}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$name" =~ ^[a-z0-9_]+$ ]]
cd "$(dirname "$0")/.."
root=/Workspace_mount/tacloop/code2/runs/fr3_components_20261217
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
case "$op" in
status)
    exec "${conn[@]}" "$host" "cd $root && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; ls dataset; ls bench 2>/dev/null || true; find /Workspace_mount/tacloop/bench/OpenViTac -maxdepth 3 -type d |head -16; if [ -f $name.log ]; then tail -n 8 $name.log; fi" ;;
results)
    exec "${copy[@]}" "$host:$root/dataset/models/$name" runs/fr3_subtasks_20261217/models/ ;;
train|space)
    script=train_fr3_time.py
    if [[ "$op" == space ]]; then script=train_fr3_space.py; fi
    rev="$(git rev-parse HEAD)"
    sha="$(git show "$rev:scripts/$script" | sha256sum | cut -d' ' -f1)"
    git archive "$rev" scripts tacloop | "${conn[@]}" "$host" "umask 077; cd $root && mkdir $name && tar -xf - -C $name"
    exec "${conn[@]}" "$host" "cd $root && umask 077 && bash -s -- $rev $name $sha $script" <<'REMOTE'
set -euo pipefail
rev="$1"; name="$2"; dir="$PWD/$name"
echo "$3  $dir/scripts/$4" | sha256sum -c -
ln -s "$PWD/roboverse_learn" "$dir/roboverse_learn"
ln -s "$PWD/runs" "$dir/runs"
test -f dataset/features/complete.json
gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0<1024 && $3+0<10 {print $1; exit}')"
test -n "$gpu" || { echo "No free GPU"; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpu" TACLOOP_JEPA_DIR=/Workspace_mount/tacloop/jepa
export PYTHONPATH="$dir" OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "H20 GPU $gpu, $name, $rev"
test ! -f "$name.log"
"$HOME/miniconda3/envs/tacloop/bin/python" -u "$dir/scripts/$4" --root "$PWD/dataset" \
    --rev "$rev" --name "$name" > "$name.log" 2>&1 || { tail -n 15 "$name.log"; exit 1; }
tail -n 4 "$name.log"
REMOTE
    ;;
*) exit 2 ;;
esac
