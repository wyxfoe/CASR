#!/usr/bin/env bash
# Offline public replay only. No weight loading, inference, simulator, or remote I/O.
set -euo pipefail
[[ $# == 1 && ! -e "$1" && ! -L "$1" ]]
umask 077
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD"
export MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" TMPDIR="$out/tmp"
mkdir "$TMPDIR" "$MPLCONFIGDIR"
pub=docs/results/st44_45_20261230_022604
(cd "$pub" && sha256sum --quiet -c RELEASE.sha256 &&
  sha256sum --quiet -c READY && sha256sum --quiet -c SHA256SUMS)
python - "$pub" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

p = Path(sys.argv[1])
for name, h in json.loads((p/"plan/frozen.json").read_text()).items():
    f = p/name if (p/name).is_file() else p/"plan"/name
    if hashlib.sha256(f.read_bytes()).hexdigest() != h:
        raise ValueError(name)
print("Frozen pre-training registry verified.")
PY
m=scripts.casr_st.analysis
python -B -m "$m" --inputs "$pub/inputs" --out "$out/tables" --complete
(cd "$out/tables" && sha256sum --quiet -c READY && sha256sum --quiet -c SHA256SUMS)
cmp "$pub/SHA256SUMS" "$out/tables/SHA256SUMS"
python -B -m "$m.figures" --plot-data "$pub/figures/plot_data" --out "$out/redraw"
for f in "$pub"/figures/fig[45]*;do cmp "$f" "$out/redraw/$(basename "$f")";done
python -B -m scripts.casr_st.controller.reset_pairs --public "$pub/reset" \
  --tables "$out/tables" --out "$out/reset"
python -B -m scripts.casr_st.inventory.acceptance --evidence "$pub/independent/evidence.json" \
  --tables "$out/tables" --compare "$pub/independent" --out "$out/independent" --require-complete
(cd "$out/independent" && sha256sum --quiet -c SHA256SUMS)
echo "Matched numeric summaries, figures, reset pairs and independent reconstruction."
