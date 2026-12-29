"""CPU annotation of only the archived requests left out of the original choice window.

The input is a read-only mirror containing already sealed Recog 07 .tar.zst
archives. Bound temporary storage to a single scene. No policy, GPU or simulator.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from paper_nf.B.common import check, digest
from paper_nf.C.frozen import Final, checksums
from paper_nf.C.supplement import annotate_one, plans


def selected(final):
    for key, selection in plans(final).items():
        r = final.archive[selection.identity]
        path = f"evidence/recog07/{r['mode']}_s{r['seed']}/{r['scene']}.tar.zst"
        check(r["archive"] == path and r["mode"] != "NF", "archive identity")
        yield key, r


def verified(target):
    files = checksums(target / "SHA256SUMS")
    check(files and all(digest(target / f) == sha for f, sha in files.items()), target.name)
    status = (target / "READY").read_text()
    check(digest(target / "SHA256SUMS") in status, "seal mismatch")


def build(source, mirror, out, scratch, partial=False):
    tasks = sorted(selected(Final(source)), key=lambda j: j[1]["archive"])
    count = 0
    out.mkdir(parents=True, exist_ok=True)
    with (out.parent / (out.name+".lock")).open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key, r in tasks:
            arc, target = mirror / r["archive"], out / key
            if not (target / "READY").exists():
                if partial and not arc.is_file():
                    continue
                check(not target.exists(), "inspect unfinished extraction")
                check(arc.is_file() and arc.stat().st_size == int(r["bytes"])
                      and digest(arc) == r["archive_sha256"], "unverified archive "+key)
                check(shutil.disk_usage(scratch).free > int(r["source_bytes"]) + (1 << 30), "low space")
                with TemporaryDirectory(dir=scratch, prefix="nf_obs_") as tmp:
                    subprocess.run(["tar", "--zstd", "-xf", str(arc), "-C", tmp, "--no-same-owner",
                                    "--no-same-permissions"], check=True)
                    annotate_one(source, Path(tmp), key, target)
            verified(target)
            count += 1
        print("Verified selected archives", count, "of", len(tasks), flush=True)
        check(partial or count == 96, "incomplete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("docs/results/adaptive_20261229_013742"))
    p.add_argument("--paths", action="store_true")
    p.add_argument("--partial", action="store_true")
    for arg in ("mirror", "out", "scratch"):
        p.add_argument("--"+arg, type=Path)
    args = p.parse_args()
    if args.paths:
        print("\n".join(r["archive"] for _, r in selected(Final(args.source))))
    else:
        check(args.mirror and args.out and args.scratch, "supply --mirror --out --scratch")
        build(args.source, args.mirror, args.out, args.scratch, args.partial)
