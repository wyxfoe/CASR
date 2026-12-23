#!/usr/bin/env bash
# Finite dev-only pi0.5 rollouts. The GPU worker is offline and exposes no network service.
set -euo pipefail
umask 077
root="$(realpath "${1:?local development root}")"
sim="${2:?simulation host}"; ssock="${3:?control socket}"; sbase="${4:?simulation project}"
host="${5:?inference host}"; hsock="${6:?control socket}"; hbase="${7:?inference project}"
op="${8:?check or run}"; name="${9:?run name}"; task="${10:?task}"
[[ "$name" =~ ^[a-z0-9_]+$ && "$sbase" =~ ^/home/[a-z0-9_]+/casr_[a-z0-9_]+$ && "$hbase" =~ ^/data/wyx/[a-zA-Z0-9_]+$ ]]
[[ "$task" == precision/04 || "$task" == dynamic/00 || "$task" == recog/03 || "$task" == recog/07 ]]
[[ "$sim" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ ]]
[[ "$ssock" =~ ^/[a-zA-Z0-9/_%.~-]+$ && "$hsock" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$op" == check || ( "$op" == run && "${11:-}" == --accept-nvidia-eula ) ]]
cd "$(dirname "$0")/.."
mode=pi05
group=pi01dev
args=()
if [[ "$op" == run ]]; then shift 11; else shift 10; fi
if (( $# )); then
    [[ $# == 3 && "$1" == --rgb && ( "$2" == act || "$2" == diffusion ) && "$3" =~ ^rgb[a-z0-9_]+$ ]]
    mode="$2"
    group="$3"
    args=(--mode "$mode" --group "$group")
fi
rev="$(git rev-parse HEAD)"
archive="$root/sources/pi_control_$rev.tar"
if [[ ! -e "$archive" ]]; then git archive --format=tar --output="$archive" "$rev" scripts tacloop; fi
hash="$(sha256sum "$archive" | cut -d' ' -f1)"
tag="${task/\//}"
ref="pi_control_${rev}_$tag.npz"
if [[ "$mode" != pi05 ]]; then ref="pi_control_${rev}_${tag}_${group}_$mode.npz"; fi
"$root/worker126/bin/python" scripts/eval_tacmind_pi.py --prepare --root "$root" --task "$task" \
    --reference "$root/sources/$ref" "${args[@]}"
conn=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=40)
copy=(rsync -rt --mkpath --ignore-existing --partial-dir=.rsync-partial --timeout=500)
"${copy[@]}" -e "${conn[*]} -S $ssock" "$archive" "$root/sources/$ref" "$sim:$sbase/sources/"
"${copy[@]}" -e "${conn[*]} -S $hsock" "$archive" "$host:$hbase/sources/"
for side in sim model; do
    if [[ "$side" == sim ]]; then socket="$ssock"; dst="$sbase"; remote="$sim"
    else socket="$hsock"; dst="$hbase"; remote="$host"; fi
    "${conn[@]}" -S "$socket" "$remote" "umask 077; cd $dst && bash -s -- $rev $hash $op $side $name" <<'REMOTE'
set -euo pipefail
archive="sources/pi_control_$1.tar"
echo "$2  $archive" | sha256sum -c -
src="pi_control/$1"
if [[ ! -e "$src/ready" ]]; then
    mkdir -p pi_control
    mkdir "$src"
    tar -xf "$archive" -C "$src"
    touch "$src/ready"
fi
if [[ "$3" == run && "$4" == sim ]]; then
    test ! -e "$5"
    test ! -e "$5.log"
    mem="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)"
    (( mem < 1500 )) || { echo "simulation GPU occupied"; exit 3; }
fi
REMOTE
done
simcmd="exec 3<&0 4>&1 1>&2; cd $sbase && bash pi_control/$rev/scripts/pi_control_peer.sh sim $op $name $task $rev $mode $group $ref"
modelcmd="exec 3<&0 4>&1 1>&2; cd $hbase && bash pi_control/$rev/scripts/pi_control_peer.sh model $op $name $task $rev $mode $group $ref"
"$root/worker126/bin/python" scripts/casr_stdio.py "${conn[@]}" -S "$hsock" "$host" "$modelcmd" \
    --peer "${conn[@]}" -S "$ssock" "$sim" "$simcmd"
if [[ "$op" == run ]]; then
    "${copy[@]}" -e "${conn[*]} -S $ssock" "$sim:$sbase/$name/" "$root/l20/$name/"
    test -s "$root/l20/$name/complete.json"
fi
