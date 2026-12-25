#!/usr/bin/env bash
# Recompute the sealed S3 development evidence offline. No SSH, launch, sampling or training.
set -euo pipefail
if [[ $# -ne 0 || -z "${CASR_EVIDENCE_REPO:-}" ]]; then
    echo 'Set CASR_EVIDENCE_REPO to the absolute evidence checkout and run this script without arguments.' >&2
    exit 2
fi
case "$CASR_EVIDENCE_REPO" in
  /*) ;;
  *) echo 'Absolute evidence path required.' >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
root="$CASR_EVIDENCE_REPO"
run="$root/runs/uni_20261225_095514"
orig="$root/runs/univtac_20261223"
test -f "$run/orchestrator/protocol_lock.json"
test -f "$root/runs/uni_20261225_083247/b/s3/train/policy.pt"
test -d "$orig"
dest=$(mktemp -d "$run/orchestrator/checks/replay.XXXXXXXX")
echo "Evidence replay directory $dest"
export PYTHONPATH="$PWD/scripts:$PWD:$root/runs/fm_boundary_20261225/checks_av/deps"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$dest/tmp" MPLCONFIGDIR="$dest/mpl"
mkdir "$TMPDIR" "$dest/checked"
git rev-parse HEAD > "$dest/revision"
python scripts/s3_campaign_ledger.py --run "$run" --evidence "$root" --out "$dest/master"
python scripts/s3_train_report.py --run "$run" --out "$dest/training"
for mode in parallel query; do
    model="$run/orchestrator/jobs/s3_$mode/01/model/meta"
    sim="$run/eval/$mode/01"
    python scripts/s3_campaign_accept.py --run "$run" --evidence "$root" --job "s3_$mode" > "$dest/accepted_$mode.json"
    cmp "$run/orchestrator/checks/accepted_$mode.json" "$dest/accepted_$mode.json"
    python scripts/s3_train_alignment.py --run "$run" --mode "$mode" > "$dest/$mode.json"
    cmp "$run/train/alignment/$mode.json" "$dest/$mode.json"
    python scripts/s3_eval_verify.py --original "$orig" --root "$sim" --job "$sim/job.json" \
        --candidate "$run/train/$mode/01/train" --worker-exit "$model/exit_code" \
        --worker-log "$model/model.log" --out "$dest/checked/$mode"
done
python scripts/s3_eval_report.py --run "$run" --verified-root "$dest/checked" --out "$dest/analysis"
python scripts/s3_probe_report.py --repo "$root" --out "$dest/probe"
python scripts/s3_probe_figures.py --tables "$dest/probe" --out "$dest/figures"
python scripts/s3_campaign_report.py --master "$dest/master" --training "$dest/training" \
    --analysis "$dest/analysis" --probes "$dest/probe" --out "$dest/report"
python scripts/s3_campaign_publish.py --run "$run" --report "$dest/report" --training "$dest/training" \
    --analysis "$dest/analysis" --probes "$dest/probe" --figures "$dest/figures" \
    --gallery "$run/artifacts/S3_gallery" --out "$dest/verified"
diff -qr "$run/artifacts/verified" "$dest/verified"
echo "All exports match $dest/verified"
