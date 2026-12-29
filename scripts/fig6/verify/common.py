"""Small, fail-closed readers. No model, network, or plotting imports."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SNAPSHOT = "c9a37c55810116ac5284dec0be8b436d319578cc"
DEPLOY = "5dd196eb02bfe2a350563ba02daa27f597ebdcae"
ADAPTIVE = "adaptive_20261229_013742"
PAPER = "paper_nf_20261229_210100"
TIMES = (48, 52, 56)
REFERENCE = {
    "replay_jobs.csv": "a88c970f0431af6a1c34d0676840ccb7d954bcba115a667b3c93b3d80ead8bed",
    "requests.csv": "aec9a35a53cbc6c1b7cb5594cfa4740e790cf540b9e08bfaaba8633b823199cb",
    "trajectories.csv": "16545ef6bc2d0c810ddd62c73b848d516b3de56b927606d97331dfd6234412aa",
    "weights.csv": "a313a42b8e108c85ece46b401b82a23920f4f721509b943c9df4d5e08cf5f117",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cpu_only():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Set CUDA_VISIBLE_DEVICES='' for this CPU check")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def safe_child(root, rel):
    path = root / rel
    check(bool(rel) and not Path(rel).is_absolute() and ".." not in Path(rel).parts
          and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), "unsafe path")
    return path


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "CSV columns")
        for row in reader:
            check(None not in row and None not in row.values(), "malformed CSV")
            yield row


def by_key(records, *fields):
    result = {}
    for row in records:
        key = tuple(row[k] for k in fields)
        check(key not in result, f"duplicate key {key}")
        result[key] = row
    return result


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        check(len(set(z.files)) == len(z.files), "duplicate NPZ array")
        return dict(z)


def output_csv(path, data, fields=None):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def output_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def seal(out):
    with (out / "SHA256SUMS").open("x", encoding="utf-8") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p != out / "SHA256SUMS":
                f.write(f"{digest(p)}  {p.relative_to(out).as_posix()}\n")
    (out / "READY").write_text(digest(out / "SHA256SUMS") + "  SHA256SUMS\n", encoding="utf-8")


def checksum_list(path, expected):
    check(digest(path) == expected, f"changed checksum file {path.name}")
    items = {}
    for row in path.read_text(encoding="utf-8").splitlines():
        value, key = row.split("  ", 1)
        key = key.removeprefix("./")
        check(len(value) == 64 and key not in items, "invalid SHA256SUMS")
        items[key] = value
    return items


def reference(root):
    for name, expected in REFERENCE.items():
        check(digest(root / name) == expected, f"changed frozen {name}")
    tracks = list(rows(root / "trajectories.csv"))
    requests = by_key(rows(root / "requests.csv"), "archive_key", "request_t")
    jobs = list(rows(root / "replay_jobs.csv"))
    weights = by_key(rows(root / "weights.csv"), "mode", "seed")
    keys = {r["archive_key"] for r in tracks}
    check(len(keys) == len(tracks) == 13 and len(jobs) == 78 and len(weights) == 6, "frozen counts")
    check(set(requests) == {(k, str(t)) for k in keys for t in TIMES}, "request set")
    check(set(by_key(jobs, "archive_key", "request_t", "replay_mode")) ==
          {(*k, m) for k in requests for m in ("V", "NF")}, "replay set")
    for j in jobs:
        k, t, m, s = (j[v] for v in ("archive_key", "request_t", "replay_mode", "train_seed"))
        record = requests[k, t]
        check(j["job_id"] == f"{k}_t{t}_{m}_s{s}" and j["role"] == (
            "self" if m == record["source_mode"] else "cross") and
            j["replay_checkpoint_sha256"] == weights[m, s]["checkpoint_sha256"]
            and all(j[f] == record[f] for f in ("source_mode", "scene", "train_seed", "noise_id")),
            "job identity")
    return tracks, requests, jobs, weights
