#!/usr/bin/env bash
# Reuse L20 Isaac 5.1. Send only pinned overlay packages and the two public validation replays.
set -euo pipefail
umask 077
root="$(realpath "${1:?local UniVTAC directory}")"
sim="$2"; ssock="$3"; sbase="$4"; host="$5"; hsock="$6"; hbase="$7"
op="$8"; name="$9"
[[ "$sim" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ ]]
[[ "$name" =~ ^[a-z0-9_]+$ && "$sbase" =~ ^/home/[a-z0-9_]+/casr_[a-z0-9_]+$ && "$hbase" =~ ^/data/wyx/casr_[a-zA-Z0-9_]+$ ]]
[[ "$ssock" =~ ^/[a-zA-Z0-9/_%.~-]+$ && "$hsock" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
case "$op" in
    check|status|stage|import|fetch) ;;
    smoke|replay|control|rgb|fm_native|fm_physical_zero) [[ "${10:-}" == --accept-nvidia-eula ]] ;;
    *) exit 2 ;;
esac
cd "$(dirname "$0")/.."
conn=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40)
cps=(rsync -rlt --mkpath --partial-dir=.rsync-partial --timeout=600 -e "${conn[*]} -S $ssock")
dst="$sbase/uni51"
ssh_sim() { "${conn[@]}" -S "$ssock" "$sim" "umask 077; cd $sbase && $1"; }
if [[ "$op" == status ]]; then
    ssh_sim "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; df -h . ; ls -lt uni51/output |head; if [[ -e uni51/output/$name/sim.log ]]; then grep -E '^RESULT|Traceback|^CHECK' uni51/output/$name/sim.log|tail -9;tail -n 9 uni51/output/$name/sim.log | cut -c1-220; fi"
    exit
fi
if [[ "$op" == fetch ]]; then
    path="$root/output/$name"
    mkdir -p "$path"
    proof="$(mktemp "$root/output/$name.XXXXXXXX")"
    ssh_sim "cd uni51/output/$name && test -s exit_code && find . -type f -print0|sort -z|xargs -0 sha256sum" > "$proof"
    grep -q '  ./sim.log$' "$proof"
    "${cps[@]}" --ignore-existing "$sim:$dst/output/$name/" "$path/"
    (cd "$path" && sha256sum --quiet -c "$proof")
    mv -n "$proof" "$path.sha256"
    echo "VERIFIED $path"
    test -s "$path/verified"
    exit
fi
if [[ "$op" == stage ]]; then
    [[ "$(git -C "$root/UniVTAC" rev-parse HEAD)" == d541e5568227ca3b66104d294f63c80acad7c52c ]]
    [[ "$(git -C "$root/IsaacLab" rev-parse HEAD)" == 3c6e67bb5c7ada942a6d1884ab69338f57596f77 ]]
    site="$root/uipc311/lib/python3.11/site-packages"
    test -f "$site/torch-2.7.0+cu126.dist-info/METADATA"
    test -d "$site/uipc/modules/Release/bin"
    ssh_sim 'mkdir -p uni51/sources uni51/output; df -h .; command -v ffmpeg || true'
    # The editable installs are added via PYTHONPATH. The transport never runs pip remotely.
    options=(--checksum --exclude=__pycache__ --exclude=.git --exclude=build --exclude='*.pyc')
    (
        cd "$root"
        "${cps[@]}" "${options[@]}" -R IsaacLab/{apps,source,VERSION} \
            UniVTAC/{assets,envs,instructions,scripts,task_config} \
            UniVTAC/third_party/TacEx/source/{tacex,tacex_assets,tacex_uipc} "$sim:$dst/"
    )
    (
        cd "$site"
        "${cps[@]}" "${options[@]}" --safe-links torch torch-* torchgen torchvision* torch_scatter* \
            nvidia nvidia_* cusparselt triton* sympy* mpmath* fsspec* typing_extensions* jinja2* markupsafe* networkx* \
            uipc pyuipc pyuipc-*.dist-info wildmeshing* "$sim:$dst/site/"
    )
    "${cps[@]}" "${options[@]}" "$root/data/isaac51/grasp_classify/hdf5/"{13,83}.hdf5 \
        "$sim:$dst/replay/grasp_classify/clean51/hdf5/"
    if [[ -e "$root/bridge/.ready" ]]; then
        "${cps[@]}" "${options[@]}" "$root/bridge/" "$sim:$dst/bridge/"
    fi
    if [[ -n "${UNIVTAC_FFMPEG:-}" ]]; then
        test -x "$UNIVTAC_FFMPEG"
        "${cps[@]}" --checksum "$UNIVTAC_FFMPEG" "$sim:$dst/bin/ffmpeg"
        ssh_sim "cd uni51 && echo '$(sha256sum "$UNIVTAC_FFMPEG"|cut -d' ' -f1)  bin/ffmpeg' | sha256sum -c -"
    fi
    echo "STAGED $dst"
    exit
fi
archive="$(mktemp "$root/deploy.XXXXXXXX.tar")"
tar --sort=name --mtime=@0 --exclude=__pycache__ --exclude='*.pyc' -cf "$archive" scripts tacloop
hash="$(sha256sum "$archive" | cut -d' ' -f1)"
echo "Deployment archive $hash revision $(git rev-parse HEAD)"
for peer in sim model; do
    if [[ "$peer" == sim && "$op" == check ]]; then continue; fi
    if [[ "$peer" == model && "$op" != check && "$op" != control && "$op" != rgb && "$op" != fm_* ]]; then continue; fi
    if [[ "$peer" == sim ]]; then
        socket="$ssock"; remote="$sim"; dir="$dst"
    else
        socket="$hsock"; remote="$host"; dir="$hbase/unidev01"
    fi
    rsync -rt --mkpath --partial-dir=.rsync-partial --timeout=400 -e "${conn[*]} -S $socket" "$archive" "$remote:$dir/sources/$hash.tar"
    "${conn[@]}" -S "$socket" "$remote" "umask 077; cd $dir && bash -s -- $hash $peer" <<'REMOTE'
set -euo pipefail
src="sources/$1"
echo "$1  $src.tar" | sha256sum -c -
if [[ ! -e "$src/ready" ]]; then
    mkdir -p "$src"
    tar -xf "$src.tar" -C "$src"
    if [[ "$2" == model ]]; then
        ln -s "$(dirname "$PWD")/extras/roboverse_learn" "$src/roboverse_learn"
        ln -s "$(dirname "$PWD")/extras/runs" "$src/runs"
    fi
    touch "$src/ready"
fi
REMOTE
done
model="cd $hbase && bash unidev01/sources/$hash/scripts/univtac_peer.sh model $op $name $hash"
client="cd $sbase && bash uni51/sources/$hash/scripts/univtac_peer.sh sim $op $name $hash"
if [[ "$op" != import && "$op" != check ]]; then client+=" --accept-nvidia-eula"; fi
if [[ "$op" == control || "$op" == rgb || "$op" == fm_* ]]; then
    exec python3 scripts/casr_stdio.py "${conn[@]}" -S "$hsock" "$host" "exec 3<&0 4>&1 1>&2; $model" \
        --peer "${conn[@]}" -S "$ssock" "$sim" "exec 3<&0 4>&1 1>&2; $client"
elif [[ "$op" == check ]]; then
    exec "${conn[@]}" -S "$hsock" "$host" "$model"
else
    exec "${conn[@]}" -S "$ssock" "$sim" "$client"
fi
