"""Shared CSV conventions and checks for the sealed development packet."""

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ADAPTIVE = "adaptive_20261229_013742"
VT = "vt_baselines_20261228_173154"
SEEDS = ("0", "1", "2")
KEY = ("queue", "scene", "seed", "mode")
MODES = ("V", "D", "NF", "Full", "DPX", "SS", "SD", "IS", "NH", "POS")
SCENES = {"T1": range(9000, 9005), "T2": range(9100, 9115), "U1": range(8800, 8805)}
TASKS = ("cap", "draw", "dispense", "gauze")
REPS = 10_000
BOOT_SEED = 20261229
NA = "N/A"
PENDING = "user_completed_pending_import"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, message):
    if a in (None, "", NA) or b in (None, "", NA):
        check(a in (None, "", NA) and b in (None, "", NA), message)
    else:
        check(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), message)


def bit(s):
    check(s in ("0", "1", "True", "False"), "missing or invalid binary outcome")
    return int(s in ("True", "1"))


def by(rows, *fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def index(rows, *fields):
    groups = by(rows, *fields)
    check(all(len(v) == 1 for v in groups.values()), f"duplicate key in {fields}")
    return {k: v[0] for k, v in groups.items()}


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
              f"bad header in {path.name}")
        rows = list(reader)
        check(all(None not in r and None not in r.values() for r in rows), f"bad row in {path.name}")
        return rows


def write(path, rows, fields=None, missing=NA):
    rows = list(rows)
    names = fields or list(dict.fromkeys(k for r in rows for k in r))
    check(names, f"empty header for {path.name}")
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, names, lineterminator="\n", restval=missing)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: missing if v in (None, "") else v for k, v in r.items()})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release(out, metadata):
    """Only expose READY once all outputs and their checksums are complete."""
    (out / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, sort_keys=True,
                                                 indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file())
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    (out / "READY").touch(exist_ok=False)


def verify_inputs(results):
    sources = {}
    for line in Path(__file__).with_name("inputs.sha256").read_text().splitlines():
        sha, name = line.split("  ")
        check(digest(results / name) == sha, f"frozen input changed: {name}")
        sources[name] = sha
    return sources


def interval(values):
    if len(values) < 2:
        return None, None
    sample = np.random.default_rng(BOOT_SEED).choice(values, (REPS, len(values)))
    # Remove machine-epsilon artifacts at the zero boundary.
    return np.round(np.percentile(sample.mean(axis=1), [2.5, 97.5]), 12)
