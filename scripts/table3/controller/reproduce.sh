#!/usr/bin/env bash
# Rebuild public tables from two independently extracted sources. No inference.
set -euo pipefail
[[ $# -ge 1 && $# -le 2 && ! -e "$1" && ! -L "$1" ]]
latex=()
if [[ $# == 2 ]]; then
  [[ $2 == --check-latex ]] && latex=(--check-latex) || exit 2
fi
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD"
pub=docs/results/table3_20261230_020507
(cd "$pub" && sha256sum -c --quiet RELEASE.sha256 && sha256sum -c --quiet SHA256SUMS)
python -m table3.controller.verify --public "$pub/master" --out "$out/primary"
python -m table3.audit --evidence "$pub/evidence.json" --out "$out/independent" \
  --require-complete --compare "$pub" "${latex[@]}"
python -m table3.controller.verify --out "$out/primary" --compare "$out/independent"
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
print("Frozen controls match.")
PY
