"""Extract only registered paired temporal frames from the sealed H20 archive."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import tarfile

import numpy as np

from adaptive_plan import encoded, require, sha
from recog07_freeze_train_data import atomic


def one(root, folder, row):
    ix = list(map(int, row["frames"].split("|")))
    path = root/row["archive"]
    require(path.resolve() == path and path.is_relative_to(root/"evidence"/"recog07")
            and path == root/f'evidence/recog07/NF_s{int(row["seed"])}/{int(row["scene"])}.tar.zst'
            and row["mode"] == "NF" and row["task"] == "recog07"
            and ix == sorted(set(ix)) and min(ix) == 0 and max(ix) <= 552, "not an eligible request")
    require(sha(path) == row["archive_sha256"], "missing signed source")
    target = folder/(row["key"]+".npz")
    require(target.parent == folder, "path")
    if not target.exists():
        frames = {}
        proc = subprocess.Popen(["zstd","-q","-dc",str(path)], stdout=subprocess.PIPE)
        with proc, tarfile.open(fileobj=proc.stdout,mode="r|") as archive:
            for f in archive:
                name = f.name.removeprefix("./")
                if name in ("raw/agentview.rgb", "raw/wristview.rgb"):
                    key = Path(name).stem
                    require(key not in frames and f.isfile() and f.size <= 553*448*448*3, name)
                    with archive.extractfile(f) as data:
                        source = np.frombuffer(data.read(),np.uint8).reshape(-1,448,448,3)
                        frames[key] = source[ix]
                        del source
            while proc.stdout.read(1<<20):
                pass
        require(proc.returncode == 0 and len(frames) == 2, "incomplete RGB record")
        with atomic(target) as stream:
            np.savez_compressed(stream, indices=np.asarray(ix,dtype=np.int64), **frames)
    return dict(key=row["key"], frames=len(ix), source=row["archive_sha256"], sha256=sha(target))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "plan", "out"):
        ap.add_argument(key,type=Path)
    ap.add_argument("digest")
    a = ap.parse_args()
    require(sha(a.plan) == a.digest and a.archive.name == "adaptive_20261229_013742", "unexpected plan")
    with a.plan.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(set(r["key"] for r in rows)) == 12 and
            sum(int(r["requests"]) for r in rows) == 109, "conditioned group changed")
    a.out.mkdir(parents=True, exist_ok=True)
    out = []
    for item in rows:
        out.append(one(a.archive, a.out, item))
        print(out[-1],flush=True)
    with atomic(a.out/"manifest.json") as f:
        f.write(encoded(out))
