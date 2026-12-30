#!/usr/bin/env bash
# Read-only CPU reanalysis of the published de-identified matrix.
# Deliberately has no training, evaluation, network or simulation mode.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd -P)
if [[ $# != 2 ]]; then
    echo 'Usage: bash reproduce.sh RESULTS_DIRECTORY FRESH_OUTPUT_DIRECTORY' >&2
    exit 2
fi
release=$(cd "$1" && pwd -P)
mkdir "$2"
dest=$(cd "$2" && pwd -P)
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-python3}
(cd "$release" && sha256sum -c --quiet SHA256SUMS)
"$py" -I -B "$src/statistics" --episodes "$release/per_episode.csv" \
    --models "$release/models.csv" --renderers "$release/renderers.csv" \
    --resets "$release/reset_inputs.csv" --draws-out "$dest/bootstrap_indices.npz" --out "$dest/tables"
"$py" -I -B "$src/crosscheck.py" --episodes "$release/per_episode.csv" \
    --tables "$dest/tables" --indices "$dest/bootstrap_indices.npz" \
    --save-distributions "$dest/paired_distributions.npz" > "$dest/independent.json"
for f in "$dest"/tables/*; do
    cmp "$f" "$release/$(basename "$f")"
done
cmp "$dest/independent.json" "$release/independent.json"
echo "PASS. Recomputed table files, intervals, signs and independent checks agree."
