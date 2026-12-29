"""Build a deterministic read-only inventory. See --help for input requirements."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from .identity import LEGACY, ROUTES, canonical, digest, require, sha
from .sealed import RESULTS, build, matrix


def emit(out, models, episodes, summary, extra=None):
    rows = list(matrix(models, episodes))
    require(len(rows) == len({(r["variant"], r["seed"], r["scene"]) for r in rows}) == 378, "matrix")
    tables = {
        "inventory.csv": rows,
        "reuse_models.csv": list(models.values()),
        "reuse_episodes.csv": list(episodes.values()),
        "routes.csv": [dict(variant=k, **asdict(r), route_sha256=digest(asdict(r)))
                       for k, r in ROUTES.items()],
        "legacy_routes.csv": [dict(mode=k, **asdict(r), variant=canonical(r) or "",
                                   disposition="reuse" if canonical(r) else "excluded_direct_feedback")
                              for k, r in LEGACY.items()],
    }
    if extra:
        tables.update(extra)
    out.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        with (out / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    summary["outputs"] = {name: sha((out / name).read_bytes()) for name in tables}
    (out / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--results", type=Path, default=RESULTS, help="frozen docs/results directory")
    parser.add_argument("--archive", type=Path, help="local Adaptive run, with full Git history available")
    parser.add_argument("--inbox", type=Path, help="controller surveys (requires --archive)")
    args = parser.parse_args()
    if args.inbox and not args.archive:
        parser.error("--inbox requires --archive for manifest and native-result hashes")
    models, episodes, summary = build(args.results)
    extra = {}
    if args.archive:
        from . import archive, snapshots
        manifests, proofs = archive.verify(args.archive, models, episodes, summary)
        extra["native_evidence.csv"] = proofs
        if args.inbox:
            snapshots.verify(args.inbox, models, episodes, summary, manifests, proofs)
    emit(args.out, models, episodes, summary, extra)
    print(json.dumps(summary["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
