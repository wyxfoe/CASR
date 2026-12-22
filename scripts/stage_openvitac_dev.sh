#!/usr/bin/env bash
# Use an isolated OpenViTac 6.1 runtime alongside, and separate from, TacMind 5.1.
set -euo pipefail
umask 077
ov="$(realpath "${1:?OpenViTac experiment root}")"
host="${2:?worker}"; socket="${3:?SSH control socket}"; dest="${4:?worker project}"
op="${5:?operation}"; name="${6:?cohort}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$socket" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$dest" =~ ^/home/[a-z0-9_]+/casr_[a-z0-9_]+$ && "$name" =~ ^[a-z0-9_]+$ ]]
cd "$(dirname "$0")/.."
release=1bf4d29a91eb52406919f4f6cd1e54e4e379e441
conn=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -S "$socket")
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500 -e "${conn[*]}")
case "$op" in
status)
    exec "${conn[@]}" "$host" "cd $dest; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv; df -h .; du -sh ov61 2>/dev/null || true; if test -d $name; then find $name -name 'demo_*.json' | wc -l; for p in $name/*.log; do if test -f \"\$p\"; then echo \"\$p\"; grep -E '^(DONE|COMPLETE|START|RESULT)|Error:|Timeout:' \"\$p\" | tail -n 2 | cut -c -156; fi; done; fi" ;;
results)
    task="${7:?task}"
    [[ "$task" == weight_classification || "$task" == hardness_classification || "$task" == pull_drawer ]]
    exec "${copy[@]}" --exclude='*.log' "$host:$dest/$name/$task/" "$ov/$name/$task/" ;;
install)
    [[ "$(git -C "$ov/OpenViTac" rev-parse HEAD)" == "$release" ]]
    out="$ov/ov61_bundle"
    mkdir -p "$out"
    if [[ ! -f "$out/venv.tar.zst" ]]; then
        tar -C "$ov/OpenViTac/.venv" --exclude='*/kit/data' --exclude='*/kit/logs' --exclude='*/kit/cache' \
            --exclude='openvitac_*.pth' --exclude='direct_url.json' --exclude='__pycache__' --exclude='*.pyc' \
            -cf - lib/python3.12/site-packages | zstd -T5 -3 > "$out/venv.tar.zst.pending"
        mv "$out/venv.tar.zst.pending" "$out/venv.tar.zst"
    fi
    if [[ ! -f "$out/python.tar.zst" ]]; then
        tar -C "$ov/pythons/cpython-3.12.16-linux-x86_64-gnu" --exclude='__pycache__' \
            -cf - bin lib include share | zstd -T3 -3 > "$out/python.tar.zst.pending"
        mv "$out/python.tar.zst.pending" "$out/python.tar.zst"
    fi
    git -C "$ov/OpenViTac" archive "$release" assets packages pyproject.toml uv.lock | zstd -T3 -3 > "$out/source.tar.zst"
    (cd "$out" && sha256sum source.tar.zst venv.tar.zst python.tar.zst > SHA256SUMS)
    "${copy[@]}" "$out/" "$host:$dest/ov61/archives/"
    exec "${conn[@]}" "$host" "cd $dest/ov61 && umask 077 && bash -s -- $release" <<'REMOTE'
set -euo pipefail
(cd archives && sha256sum -c SHA256SUMS)
if ! test -f .ready; then
    mkdir python source
    tar -I zstd -xf archives/python.tar.zst -C python
    tar -I zstd -xf archives/venv.tar.zst -C python
    tar -I zstd -xf archives/source.tar.zst -C source
    printf '%s\n' "$PWD"/source/packages/*/src > python/lib/python3.12/site-packages/ov_project.pth
    echo "$1" > source/UPSTREAM
    touch .ready
fi
python/bin/python -B -c 'import cv2,numpy,torch;from openvitac_cli.runner import resolve_task;print(torch.__version__,torch.cuda.get_device_name(0),resolve_task("pull_drawer",sensor="gsmini").timeout_s)'
REMOTE
    ;;
collect) ;;
*) exit 2 ;;
esac
[[ "${7:-}" == --accept-nvidia-eula ]]
task="${8:?task}"
[[ "$task" == weight_classification || "$task" == hardness_classification || "$task" == pull_drawer ]]
rev="$(git rev-parse HEAD)"
archive="$ov/ov61_bundle/casr_$rev.tar"
git archive --format=tar --output="$archive" "$rev" scripts tacloop
hash="$(sha256sum "$archive" | cut -d' ' -f1)"
"${copy[@]}" "$archive" "$host:$dest/ov61/archives/"
exec "${conn[@]}" "$host" "cd $dest && umask 077 && bash -s -- $name $rev $release $task $hash" <<'REMOTE'
set -euo pipefail
base="$PWD"
name="$1"; rev="$2"; task="$4"
test -f ov61/.ready && [[ "$(cat ov61/source/UPSTREAM)" == "$3" ]]
echo "$5  ov61/archives/casr_$rev.tar" | sha256sum -c -
if ! test -f "ov61/$rev/ready"; then
    mkdir "ov61/$rev"
    tar -xf "ov61/archives/casr_$rev.tar" -C "ov61/$rev"
    touch "ov61/$rev/ready"
fi
mkdir -p "$name"
log="$(mktemp "$base/$name/$task.XXXXXXXX.log")"
echo "$log"
cd ov61/source
ulimit -c 0
export OPENVITAC_ASSETS="$PWD/assets" PATH="$base/ov61/python/bin:$PATH" PYTHONNOUSERSITE=1
export OMNI_KIT_ACCEPT_EULA=YES HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
for attempt in {1..18}; do
    [[ ! -s "$base/$name/$task/complete.json" ]] || break
    python -u "$base/ov61/$rev/scripts/collect_openvitac_limited.py" --root "$base/$name" \
        --task "$task" --limit 2 >> "$log" 2>&1 || {
        tail -n 25 "$log"; exit 1
    }
done
test -s "$base/$name/$task/complete.json"
tail -n 3 "$log"
REMOTE
