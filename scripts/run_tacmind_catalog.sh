#!/usr/bin/env bash
# A finite, sequential evaluation of the official Recog 07 scene list on a single renderer.
# Run explicitly. Never replace an earlier score or assume that losing an SSH client ended a run.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="${1:?local development root}"
host="${2:?simulation host}"
sock="${3:?socket}"
base="${4:?work directory}"
[[ "${5:-}" == --accept-nvidia-eula && "$#" -gt 5 ]] || exit 2
shift 5
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9@_.-]*$ && "$sock" =~ ^/[a-zA-Z0-9/_%.~-]+$ ]]
[[ "$base" =~ ^/home/[a-z0-9_]+/casr_[a-z0-9_]+$ ]]
py="${CASR_PYTHON:-python3}"
sshcmd=(ssh -T -S "$sock" -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 "$host")
shared=("$root" "$host" "$sock" "$base")
for look in "$@"; do
    case "$look" in
        lighting_warm|lighting_cool|lighting_night|lighting_fluorescent|camera_left|camera_right|camera_high|camera_low|camera_far_110|camera_far_120|scale_085|scale_090) ;;
        *) echo "Unknown preset" >&2; exit 2 ;;
    esac
    name="std07_${look}_a"
    dst="$root/l20/$name"
    printf '%s checking %s\n' "$(date -u)" "$name"
    if [[ ! -s "$dst/complete.json" ]]; then
        state="$("${sshcmd[@]}" "cd $base || exit 3
            if [ -s $name/complete.json ]; then echo done
            elif [ -e $name ] || [ -e $name.log ]; then echo unfinished
            else nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits
            fi")"
        if [[ "$state" != done ]]; then
            [[ "$state" =~ ^[0-9]+$ && "$state" -lt 1400 ]] || { echo "Busy or unfinished $name"; exit 3; }
            [[ ! -e "$root/sources/$name.tar" ]] || { echo "Unpublished archive $name"; exit 3; }
            printf '%s starting %s at %s\n' "$(date -u)" "$name" "$(git rev-parse HEAD)"
            bash scripts/stage_tacmind_sim.sh "${shared[@]}" pilot "$name" --accept-nvidia-eula \
                --tasks recog/07 --modes vision parallel query hybrid --look "$look"
        fi
    fi
    bash scripts/sync_tacmind_evidence.sh "${shared[@]}" "$name"
    "$py" -B - "$root" "$name" "$look" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
from report_tacmind_generalization import report
from tacmind_rollout import checksum,require
root,name,look=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
p=root/"l20"/name
if (p/"launcher.exit").is_file():
    require((p/"launcher.exit").read_text().strip()=="0","failed remote process")
if (p/"source.sha256").is_file():
    require(checksum(root/"sources"/(name+".tar"))==(p/"source.sha256").read_text().strip(),
            "different source archive")
r=report(root,[name])
trials=r["runs"][look]["trials"]
print("VERIFIED",look,{k:v["totals"]["successes"] for k,v in trials.items()},flush=True)
PY
done
