"""Controller-only Recog 07 ACT-Tactile checks, native dispatch and CPU extraction."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    project = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(project / "scripts"), str(project)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("preflight", "run", "_worker", "extract"):
        p = subs.add_parser(name, allow_abbrev=False)
        if name != "extract":
            p.add_argument("--root", type=Path, required=True)
            p.add_argument("--revision", required=True)
        if name in ("preflight", "extract"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("run", "_worker"):
            p.add_argument("--preflight", type=Path, required=True)
        if name == "_worker":
            p.add_argument("--fd", type=int, required=True)
        elif name == "run":
            p.add_argument("--worker", type=Path, required=True)
            p.add_argument("--worker-path", default="")
            p.add_argument("--queue", type=Path, required=True)
        elif name == "extract":
            p.add_argument("--episode", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "extract":
        from paper_nf.A.archive import extract
        return extract(args.episode, args.out)
    args.root = args.root.resolve(strict=True)
    if args.action == "preflight":
        from paper_nf.A.worker import preflight
        return preflight(args.root, args.revision, args.out)
    args.preflight = args.preflight.resolve(strict=True)
    if args.action == "_worker":
        from paper_nf.A.worker import serve
        return serve(args)
    from paper_nf.A.rollout import run
    return run(args)


if __name__ == "__main__":
    main()
