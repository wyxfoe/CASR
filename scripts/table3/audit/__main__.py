"""Run with PYTHONPATH=scripts:. python -m table3.audit --help."""
import argparse
import json
from pathlib import Path

from .common import HISTORICAL, read, require, sha
from .native import collect
from .release import build


def main():
    parser = argparse.ArgumentParser(description="Rebuild Table 3 from private receipts or safe evidence.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="private Table 3 run root")
    source.add_argument("--evidence", type=Path, help="sanitized evidence.json")
    parser.add_argument("--old", type=Path, help="private Adaptive root, defaults to sibling of --run")
    parser.add_argument("--video-cache", type=Path, help="private cache for identical decoded video bytes")
    parser.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--check-latex", action="store_true", help="compile at 234, 240 and 252 pt")
    parser.add_argument("--compare", type=Path, help="compare each rebuilt file against a previous release")
    parser.add_argument("--require-complete", action="store_true", help="return nonzero on any missing key or score")
    args = parser.parse_args()
    if args.run:
        old = args.old or args.run.parent / HISTORICAL
        data = collect(old, args.run, args.video_cache)
    else:
        data = read(args.evidence)
    audit = build(data, args.out, latex=args.check_latex)
    print(json.dumps(audit, sort_keys=True, indent=2))
    if args.compare:
        for f in sorted(args.out.iterdir()):
            require(sha(f) == sha(args.compare / f.name), f"rebuild differs: {f.name}")
    if args.require_complete:
        require(audit["models"] == 18 and audit["terminals"] == audit["correct_lift_coverage"] ==
                audit["decoded"] == 360, "incomplete Table 3, see exceptions.csv")


if __name__ == "__main__":
    main()
