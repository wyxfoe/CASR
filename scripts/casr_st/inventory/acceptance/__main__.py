"""Native acceptance or deterministic replay from the exported evidence file."""
import argparse
import json
import os
from pathlib import Path

from ..identity import ADAPTIVE, require, sha
from .common import RUN, TABLE, checksum, hex_id, present, read
from .compare import compare_tables
from .release import build, render


def absolute(value):
    path = Path(os.path.abspath(value))
    require(path.resolve() == path, "linked path")
    return path


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=absolute, help="local Section 4.4/4.5 root")
    source.add_argument("--evidence", type=absolute, help="portable evidence.json with SHA256SUMS or pinned digest")
    p.add_argument("--evidence-sha256", help="independently recorded digest of evidence.json")
    p.add_argument("--old", type=absolute, help="adaptive reference root, defaults to sibling of --run")
    p.add_argument("--current", type=absolute, help="explicitly supplied sealed Table 3 root")
    p.add_argument("--out", required=True, type=absolute, help="empty or nonexistent destination")
    p.add_argument("--fits-only", action="store_true", help="audit only the 15 frozen fit endpoints and source snapshots")
    p.add_argument("--require-complete", action="store_true", help="exit 2 after writing any remaining gaps")
    p.add_argument("--compare", type=absolute, help="require a byte-identical previous acceptance release")
    p.add_argument("--tables", type=absolute, help="optionally check independently generated result CSVs by key")
    args = p.parse_args(argv)
    if args.run and args.evidence_sha256 or args.evidence and (args.old or args.current):
        p.error("use --old/--current with --run and --evidence-sha256 with --evidence")
    if args.fits_only and (not args.run or args.current or args.tables):
        p.error("--fits-only requires --run and reads no episode or analysis inputs")
    return args


def destination(path, inputs=()):
    dest = path.absolute()
    require(dest.resolve() == dest and not dest.is_symlink(), "linked or ambiguous output path")
    require(not dest.exists() or dest.is_dir() and not any(dest.iterdir()), "destination is not empty")
    for ancestor in (dest, *dest.parents):
        require(ancestor.name not in (ADAPTIVE, TABLE), "protected historical batch")
        if ancestor.name == RUN:
            require(dest.is_relative_to(ancestor / "A") and dest != ancestor / "A", "protected run directory")
    for root in inputs:
        if root is not None:
            require(not dest.is_relative_to(root.resolve()), "destination within read-only input")
    return dest


def replay(path, pin):
    if not pin:
        sums = path.with_name("SHA256SUMS")
        require(present(sums), "supply --evidence-sha256 or adjacent SHA256SUMS")
        records = [line.split("  ", 1) for line in sums.read_text().splitlines()]
        hits = [k for k, name in records if name == path.name]
        require(len(hits) == 1, "missing or ambiguous evidence digest")
        pin = hits[0]
    return read(path, hex_id(pin))


def publish(dest, outputs):
    # Never replace an existing release. The manifest is always written last.
    dest.mkdir(parents=True, exist_ok=True)
    require(not any(dest.iterdir()) and dest.resolve() == dest, "output changed during verification")
    for name, payload in outputs.items():
        with (dest / name).open("xb") as stream:
            stream.write(payload)
        checksum(dest / name, sha(payload))


def main(argv=None):
    args = arguments(argv)
    out = destination(args.out, (args.old, args.current, args.tables, args.compare))
    if args.run:
        root = args.run.absolute()
        old = (args.old or root.parent / ADAPTIVE).absolute()
        current = args.current.absolute() if args.current else None
        if args.fits_only:
            from .endpoints import audit_fits, render_fits
            audit = audit_fits(root, old)
            outputs = render_fits(audit)
            if args.compare:
                for name, payload in outputs.items():
                    checksum(args.compare / name, sha(payload))
            publish(out, outputs)
            print(json.dumps(dict(audit["report"], sums_sha256=sha(outputs["SHA256SUMS"])), sort_keys=True))
            return 0
        from .extract import collect
        data = collect(root, old, current)
    else:
        data = replay(args.evidence.absolute(), args.evidence_sha256)
    report, tables = build(data)
    outputs = render(data, report, tables)
    result = dict(complete=report["complete"], current_status=report["current_status"],
                  new=report["new"], historical=report["historical"], exceptions=report["exceptions"],
                  evidence_sha256=sha(outputs["evidence.json"]), sums_sha256=sha(outputs["SHA256SUMS"]))
    if args.tables:
        result["compared"] = compare_tables(args.tables.absolute(), tables)
    if args.compare:
        for name, payload in outputs.items():
            checksum(args.compare.absolute() / name, sha(payload))
        result["identical_files"] = len(outputs)
    publish(out, outputs)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 2 if args.require_complete and not report["complete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
