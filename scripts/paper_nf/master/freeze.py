"""Package only the non-image evidence required by the public CPU rebuild.

Local storage must be under the campaign root. Do not package raw sensor,
checkpoint or connectivity files. A partial export cannot be released as final.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import shutil
from pathlib import Path

from current import verify
from inventory import (ACT, DP, UNI, check, digest, dumps, files_ok, index,
                       read, rows, write)

PLAN = "165e2bea8ccd35e0f19d4cf57d4004ac758cd8c5a4abb8da7b9e5ae9713c8a38"


def copyfile(path, dest):
    check(path.is_file() and not dest.exists(), dest.name)
    shutil.copyfile(path, dest)
    check(digest(path) == digest(dest), path.name)


def zipped(dest, data):
    data = list(data)
    with dest.open("xb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as f:
        with io.TextIOWrapper(f, encoding="utf-8", newline="") as text:
            out = csv.DictWriter(text, fieldnames=list(data[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(data)


def checkpoints(source, dest):
    models = rows(source)
    for m in models:
        if m["task"] == UNI and m["mode"] in (ACT, DP):
            check("observation.state" in m["norm"], "UniVTAC archived normalization")
            m["norm"] = "stats_repr_sha256=" + hashlib.sha256(m["norm"].encode()).hexdigest()
    write(dest, models)


def freeze(run, native, out):
    master = run / "M"
    locked = master / "locked"
    plan = read(locked / "frozen_plan.json")
    evidence = read(native / "evidence.json")
    check(digest(locked / "frozen_plan.json") == evidence["plan"] == PLAN, "unrecognized plan")
    files_ok(locked, plan["inventory"], plan["inventory"])
    files_ok(native, evidence["hashes"], evidence["hashes"])
    check((run / "B/frozen/READY").is_file(), "lift supplement incomplete")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("external_inventory.csv", "internal_proof.csv", "frozen_plan.json"):
        copyfile(locked / name, out / name)
    checkpoints(locked / "checkpoint_manifest.csv", out / "checkpoint_manifest.csv")
    copyfile(master / "preflight01.json", out / "preflight01.json")
    baseline = run / "A/external"
    check(read(baseline / "READY")["SHA256SUMS"] == digest(baseline / "SHA256SUMS"), "external handoff")
    sha = next(line.split()[0] for line in (baseline / "SHA256SUMS").read_text().splitlines()
               if line.split()[-1] == "per_episode.csv")
    check(digest(baseline / "per_episode.csv") == sha, "external archive index")
    legacy = [{k: row[k] for k in ("queue", "method", "seed", "scene", "path", "video", "video_sha256",
                                   "current_visibility", "sensor_sha256", "request_index_sha256")}
              for row in rows(baseline / "per_episode.csv") if row["cohort"] == "VT"]
    check(len(legacy) == 15, "legacy media coverage")
    write(out / "legacy_media.csv", legacy)
    copyfile(run / "B/frozen/object_lifts.csv", out / "object_lifts.csv")
    for name in ("external_episodes.csv", "external_receipts.csv", "external_resets.csv", "rgb_reference.csv"):
        copyfile(native / name, out / name)
    zipped(out / "external_requests.csv.gz", rows(native / "external_requests.csv"))
    accepted = index(rows(native / "external_receipts.csv"), "book")
    check(len(accepted) == evidence["new"], "unexpected terminal count")
    views, audit = [], []
    for i, job in enumerate(plan["allowed"]):
        book = job["book"]
        if (book,) not in accepted:
            check(evidence["partial"], "absent new receipt")
            continue
        base = (master / "current" if i else run / "A/visibility") / book
        media = master / "external/media" / book
        s = verify(job, base, media)
        r = accepted[book,]
        check(s["receipt_sha256"] == r["receipt_sha256"], "changed ACT terminal")
        audit.append(dict(book=book, **read(base / "READY")))
        views.extend(dict(book=book, **row) for row in rows(base / "requests.csv"))
    write(out / "current_hashes.csv", audit)
    zipped(out / "act_current.csv.gz", views)
    before = dict(evidence["hashes"])
    for src in ("external_requests.csv",):
        check(before[src] == hashlib.sha256(gzip.decompress((out / (src+".gz")).read_bytes())).hexdigest(),
              "timing transfer")
    # Bind the full private normalization manifest through the immutable plan.
    dumps(out / "inputs.json", dict(plan_sha256=PLAN, partial=evidence["partial"],
                                     redaction="Only UniVTAC VT normalization vectors replaced by SHA256 of archived repr.",
                                     receipt_count=len(accepted), files={
                                         p.name: digest(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("run", "native", "out"):
        p.add_argument("--" + a, required=True, type=Path)
    freeze(**vars(p.parse_args()))
