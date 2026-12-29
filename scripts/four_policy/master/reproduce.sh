#!/usr/bin/env bash
# Public CPU reconstruction only. Caller supplies a new directory.
set -euo pipefail
[[ $# == 1 && ! -e "$1" && ! -L "$1" ]]
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD" PYTHONDONTWRITEBYTECODE=1
f=docs/results/four_policy_20261230_012340
if [[ -f "$f/SHA256SUMS" ]];then (cd "$f" && sha256sum --quiet -c SHA256SUMS);fi
(cd "$f" && sha256sum --quiet -c audit_SHA256SUMS)
(cd "$f/archive" && sha256sum --quiet -c archive_SHA256SUMS)
python -m four_policy.audit --archive "$f/archive" --results docs/results \
    --master-native "$f/master/native_check.csv" --coverage "$f/coverage_after.csv" \
    --out "$out/tables" --checkpoints "$f/checkpoint_manifest.csv" \
    --storage-index "$f/fr3_storage.csv" --require-complete
python -m four_policy.audit.release --tables "$out/tables" --against "$f" --archive "$f/archive" \
    --storage-index "$f/fr3_storage.csv"
python -m four_policy.master.publication "$f" "$f/master" "$out/check" --tables "$out/tables"
for item in coverage_after.csv job_ledger.csv protocol_diff.csv; do
    cmp "$f/$item" "$out/check/$item"
done
cmp "$f/master/fr3_total_sse.csv" "$out/check/fr3_total_sse.csv"
python - "$f" docs/results/paper_nf_20261229_210100 <<'PY'
from pathlib import Path
import sys,csv
q, legacy = map(Path, sys.argv[1:])
def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))
jobs={r['book']:r for r in read(q/'job_ledger.csv') if r['scene_id']}
audit={r['book']:r for r in read(q/'archive/native_checks.csv')}
by_task=read(q/'crosscheck/release_revisions.csv')
old={r['book']:r for r in read(legacy/'tables/per_episode.csv')}
if len(jobs)!=300 or len(by_task)!=300 or set(jobs)!=set(audit) or set(jobs)!={r["book"] for r in by_task}:
    raise ValueError("non-unique revision map")
for r in by_task:
    k=r['book']
    receipt=old[k] if r['source']=='prior' else audit[k]
    if not (r['training_revision']==jobs[k]['revision'] and r['rollout_revision']==receipt['revision']
            and r['receipt_sha256']==receipt['receipt_sha256']==jobs[k]['receipt_sha256']==audit[k]['receipt_sha256']):
        raise ValueError("revision mismatch "+k)
print("300 execution revisions, including",
      sum(r['training_revision']!=r['rollout_revision'] for r in by_task),"different from training.")
PY
