#!/usr/bin/env bash
# CPU-only replay of development receipts. Never connects to the experiment hosts.
set -euo pipefail
if [[ "$#" -ne 2 ]]; then
    echo 'usage: bash scripts/adaptive_recompute.sh EXISTING_CAMPAIGN NEW_OUTPUT' >&2
    exit 64
fi
R="$(realpath -e "$1")"
A="$(realpath -m "$2")"
# Keep work inside the chosen analysis tree or completely outside the original run.
if [[ "$A/" == "$R/"* && "$A/" != "$R/analysis/"* ]] || [[ -e "$A" ]]; then
    echo 'use a new analysis directory' >&2
    exit 73
fi
cd "$(dirname "$(dirname "$(realpath "$0")")")"
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
mkdir "$A"
mkdir "$A/logs"
# Calls without --download or --verify-remote below only read already transferred receipts.
python scripts/adaptive_accounting.py --run "$R" --terminal --out "$A/resources" > "$A/logs/resources.log"
python scripts/adaptive_evidence.py --run "$R" --require-complete --out "$A/archive"
python scripts/adaptive_provenance.py --run "$R" --out "$A/provenance"

replay_episodes() {
    local -a clocks
    clocks=("$R"/timing/recog07/{V,D,IS,Full,DPX}_s0 "$R"/timing/univtac_grasp_classify/{V,D,Full,NF}_s0)
    python -m adaptive_audit --run "$R" --out "$A/first" --timing "${clocks[@]}" --require-complete
    python -m adaptive_audit --run "$R" --out "$A/audit" --timing "${clocks[@]}" --require-complete --compare "$A/first"
    python scripts/adaptive_nf_clocks.py --run "$R" --audit "$A/audit" --out "$A/nf"
    python scripts/adaptive_fr3_uncertainty.py --run "$R" --audit "$A/audit" --out "$A/crossed"
    python scripts/adaptive_gradient_evidence.py --run "$R" --audit "$A/audit" --out "$A/geometry"
    python scripts/adaptive_event_gates.py --audit "$A/audit" --out "$A/events"
    python scripts/adaptive_figures.py --audit "$A/audit" --out "$A/figures"
}

decode_media() {
    python scripts/adaptive_videos.py --run "$R" --out "$A/videos" --workers 4 --require-complete
    python scripts/adaptive_gallery.py --run "$R" --videos "$A/videos" --out "$A/videos/gallery.html"
    ( cd "$A/videos" && sha256sum -c SHA256SUMS --quiet )
}

fixed_probes() {
    python scripts/adaptive_probe_report.py --run "$R" --out "$A/probes"
    python scripts/adaptive_probe_report.py --run "$R" --out "$A/probes" --verify
}

replay_episodes > "$A/logs/numeric.log" 2>&1 &
num=$!
decode_media > "$A/logs/movies.log" 2>&1 &
vid=$!
fixed_probes > "$A/logs/probes.log" 2>&1 &
grad=$!
rc=0
for p in "$num" "$vid" "$grad"; do
    wait "$p" || rc=1
done
if ((rc)); then
    echo "inspect $A/logs" >&2
    exit "$rc"
fi
python scripts/adaptive_packet.py --run "$R" --audit "$A/audit" --provenance "$A/provenance" \
    --geometry "$A/geometry" --probes "$A/probes" --events "$A/events" --crossed "$A/crossed" --videos "$A/videos" \
    --archive "$A/archive" --resources "$A/resources" --out "$A/data"
python scripts/adaptive_packet_check.py --data "$A/data" | tee "$A/logs/independent.json"
python scripts/adaptive_publication.py --data "$A/data" --out "$A/tables"
python scripts/adaptive_live.py --data "$A/data" --out "$A/comparison"
python scripts/adaptive_reselection.py --data "$A/data" --run "$R" --out "$A/after"
python scripts/adaptive_first_packet.py --data "$A/data" --run "$R" --out "$A/initial" --pilot-csv "$A/pilots.csv"
python scripts/adaptive_wall_time.py --data "$A/data" --run "$R" --out "$A/wall"
python scripts/adaptive_history_viewer.py --run "$R" --data "$A/data" --out "$A/videos/history.html"
(
    cd "$A/videos"
    sha256sum gallery.html history.html > VIEWERS.sha256
    sha256sum --quiet -c VIEWERS.sha256
)
