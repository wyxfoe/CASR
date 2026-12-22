#!/usr/bin/env bash
# Run the pinned TacMind simulator only. Each invocation has a new results directory.
set -euo pipefail
base="$(realpath "${1:?root}")"
name="${2:?new run name}"
action="${3:?replay or pilot}"
[[ "$name" =~ ^[a-z0-9_-]+$ && "${4:-}" == "--accept-nvidia-eula" ]] || exit 2
shift 4
project="$(cd "$(dirname "$0")/.." && pwd)"
out="$base/$name"
[[ ! -e "$out" && ! -e "$out.log" ]]
mkdir "$out"
set -o noclobber
export OMNI_KIT_ACCEPT_EULA=YES HEADLESS=1 LIVESTREAM=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_HOME="${CUDA_HOME:-/home/sia/miniforge3/envs/RoboTwin}"
export PATH="$base/sim51/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
sim="$base/isaac-sim-5.1.0"
py="$base/sim51/bin/python"
set +u
source "$sim/setup_conda_env.sh"
set -u
cd "$base/TacMind"
ulimit -c 0
export PYTHONPATH="$PWD:$PYTHONPATH"
# The Conda base interpreter's ICU needs the matching libstdc++ before Kit loads the system one.
cpp="$(dirname "$(dirname "$(realpath "$py")")")/lib/libstdc++.so.6"
if [[ -f "$cpp" ]]; then export LD_PRELOAD="$cpp${LD_PRELOAD:+:$LD_PRELOAD}"; fi
# Keep scene geometry resident, as in the local OpenViTac headless configuration.
kit=(--kit_args "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false")
if [[ -f UPSTREAM ]]; then revision="$(cat UPSTREAM)"; else revision="$(git rev-parse HEAD)"; fi
[[ "$revision" == c32136505ccd13ff919e7bb9623d27617e1466b2 ]]
case "$action" in
    replay)
        tasks=(precision/04 dynamic/00)
        if [[ "${1:-}" == --tasks ]]; then
            [[ $# == 2 && ( "$2" == precision/04 || "$2" == dynamic/00 || "$2" == recog/03 || "$2" == recog/07 ) ]] || exit 2
            tasks=("$2")
            shift 2
        fi
        for task in "${tasks[@]}"; do
            key="${task/\//}"
            path="$base/hdf5/$task/episodes"
            case "$task" in
                precision/04) file="$path/precision4_seed20000.hdf5" ;;
                recog/03|recog/07)
                    file="$base/hdf5/$task/$("$py" -c 'import sys,json,pathlib
d=pathlib.Path(sys.argv[1]); seed=int(json.loads((d/"verified.json").read_text())["split"]["train"][0].split("/")[-1])
print(next(row["file"] for row in json.loads((d/"collection.json").read_text())["episodes"] if row["seed"]==seed))' "$base/hdf5/$task")" ;;
                dynamic/00)
                    file="$path/dynamic0_seed1200000.hdf5"
                    "$py" -c 'import torch, cuda.core; from curobo._src.curobolib.backends import get_backend_name; print(get_backend_name())'
                    ;;
            esac
            "$py" -u -m benchmark.expert.replay "$file" --headless --device cuda:0 \
                --report "$out/$key.json" "${kit[@]}" "$@" > "$out/$key.log" 2>&1 || {
                tail -n 24 "$out/$key.log"
                exit 1
            }
            test -s "$out/$key.json"
            cat "$out/$key.json"
        done
        ;;
    pi)
        "$py" -u "$project/scripts/eval_tacmind_pi.py" --root "$base" --out "$out" \
            --headless --device cuda:0 "${kit[@]}" "$@" > "$out.log" 2>&1 || {
            tail -n 28 "$out.log"
            exit 1
        }
        test -s "$out/complete.json"
        tail -n 6 "$out/complete.json"
        ;;
    pilot|preview)
        flags=()
        if [[ "$action" == preview ]]; then flags+=(--preview); fi
        "$py" -u "$project/scripts/eval_tacmind.py" --root "$base" --out "$out" \
            --worker "${CASR_WORKER_PYTHON:-/home/sia/miniforge3/envs/lfpilot/bin/python}" \
            --headless --device cuda:0 "${kit[@]}" "${flags[@]}" "$@" > "$out.log" 2>&1 || {
            tail -n 32 "$out.log"
            exit 1
        }
        test -s "$out/complete.json"
        tail -n 4 "$out/complete.json"
        ;;
    *) exit 2 ;;
esac
