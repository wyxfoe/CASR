"""Read-only CASR Adaptive development audit. Set PYTHONPATH to scripts and the repository root.

python -m adaptive_audit --run R --out NEW
python -m adaptive_audit --run R --out SECOND --compare NEW --require-complete

Exit 0 for a consistent snapshot (missing keys are permitted by default), 1 for
quarantined data or changed comparison tables, 2 for incomplete required coverage.
Every invocation creates a new output directory. No training or simulation calls.
Use R/media/TASK/MODE_sSEED/SCENE/score.json and optionally video.mp4. A score
in the original scene directory remains readable. Dual exports must match.
audit.json lists each CSV, row count and SHA-256. ledger.csv includes all plan
keys. Inspect coverage.csv, episodes.csv, paired.csv, reset_differences.csv,
fr3_summary.csv, probe_coverage.csv, online_latency.csv and exceptions.csv first.
--require-complete checks the model, scene, probe and video receipt coverage.
--timing takes E's replay directories separately, each with a completed.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .audit import encoded, publish, run_audit


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m adaptive_audit", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path, help="compare CSV bytes and audit.json conclusions to a previous export")
    p.add_argument("--timing", nargs="+", type=Path, default=[], action="extend",
                   help="explicit local E timing directories under the run, each containing timing.json")
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args(argv)
    report, tables = run_audit(args.run, args.timing)
    publish(args.run, args.out, report, tables, args.compare.resolve(strict=True) if args.compare else None)
    print(encoded({k: v for k, v in report.items() if k in ("counts", "probes", "complete", "invalid", "changed_tables")}))
    if report["invalid"] or report.get("changed_tables"):
        return 1
    if args.require_complete and not report["complete"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
