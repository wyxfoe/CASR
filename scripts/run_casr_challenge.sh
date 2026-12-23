#!/usr/bin/env bash
# Short, physical tests. All outputs are distinct from the original split.
set -euo pipefail
root="$(realpath "${1:?OpenViTac experiment root}")"
name="${2:?development cohort}"
action="${3:?collect or takeover}"
[[ "${4:-}" == "--accept-nvidia-eula" && "$name" =~ ^[a-z0-9_]+$ ]] || exit 2
shift 4
project="$(cd "$(dirname "$0")/.." && pwd)"
base="$root/crossed/$name"
[[ "$name" == challenge_* ]]
mkdir -p "$base"
cd "$root/OpenViTac"
case "$action" in
  collect) file=collect_casr_challenge; out="$base/expert" ;;
  recover) file=recover_casr_challenge; out="$base/expert" ;;
  m03a|m03b|weight|hardness)
    file=casr_physical_record
    out="$project/runs/casr_main_experiments"
    set -- --cohort "$base" --case "$action"
    ;;
  takeover)
    file=takeover_casr
    out="$base/takeover"
    set -- --root "$root" --worker "${CASR_TRAIN_PYTHON:-$HOME/miniforge3/envs/lfpilot/bin/python}" "$@"
    ;;
  *) exit 2 ;;
esac
[[ ! -f "$out/complete.json" ]]
log="$(mktemp "$base/$action.XXXXXXXX.log")"
echo "Log $log"
ulimit -c 0
OMNI_KIT_ACCEPT_EULA=YES HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    .venv/bin/python -u "$project/scripts/$file.py" --out "$out" "$@" > "$log" 2>&1 || {
        tail -n 30 "$log"; exit 1
    }
if [[ "$action" == collect || "$action" == recover ]]; then test -s "$out/complete.json"; fi
grep '^FINISHED' "$log"
