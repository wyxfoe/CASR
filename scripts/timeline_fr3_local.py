"""Local original JPEGs for repeated native-pixel inspection of 32-row clips only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import h5py

from scripts.timeline_fr3_archive import Archive, STREAMS, atomic, check_slice, images, require, table
from scripts.timeline_fr3_events import verified
from scripts.timeline_fr3_review import review_list


def union(clips):
    """Return the exact union of requested [start, stop) ranges within one episode."""
    bounds = []
    for c in sorted(clips, key=lambda t: t["start"]):
        if bounds and c["start"] <= bounds[-1][1]:
            bounds[-1][1] = max(bounds[-1][1], c["stop"])
        else:
            bounds.append([c["start"], c["stop"]])
    return bounds


def cache(a):
    by_ep = defaultdict(list)
    for c in review_list(a):
        by_ep[c["episode"]].append(c)
    index, files = [], []
    dst = a.out / "cache" / "legal"
    dst.mkdir(parents=True, exist_ok=False)
    for ep, clips in by_ep.items():
        r = a.allowed[ep]
        data = verified(a, ep)
        bounds = union(clips)
        path = dst / (ep + ".zip")

        def write(f):
            with h5py.File(r["hdf5_path"], "r") as h, ZipFile(f, "w", compression=ZIP_STORED) as z:
                for lo, hi in bounds:
                    check_slice(r["start"], r["stop"], lo, hi)
                    for camera in STREAMS[:2]:
                        for i, buf in enumerate(images(h, r, lo, hi, camera), lo):
                            digest = hashlib.sha256(buf).hexdigest()
                            require(digest.encode() == data[camera][i - r["start"]], "source changed")
                            member = f"{camera}/{i}.jpg"
                            z.writestr(member, buf)
                            index.append(dict(split=r["split"], episode=ep, frame=i, view=camera,
                                              archive=str(path.relative_to(a.out)), member=member,
                                              jpeg_sha256=digest))
        atomic(path, write)
        files.append(path)
        print(ep, len(index), flush=True)
    files.append(a.out / "legal_jpeg_index.csv")
    table(files[-1], index)
    a.receipt("local", files, dict(episodes=len(by_ep), frame_views=len(index), unique_rows=len(index)//2),
              ["Local read-only JPEG cache of camera clips only. Tactile remains in the source archive."],
              access="ZipFile.read(member) after checking bounds and looking up legal_jpeg_index.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    cache(Archive(p.parse_args().out))
