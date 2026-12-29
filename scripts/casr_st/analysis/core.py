"""Shared file formats. The public build reads only frozen numeric evidence."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

from scripts.paper_nf.C.frozen import check, checksums, digest, group_by, joined, rows, unique, verified

TASK = "recog07"
OLD = ("V", "D", "NF")
NEW = ("V_SPAVG", "D_SPAVG", "NF_SPAVG", "V_SHORT", "NF_SHORT")
CURRENT = ("V_CUR", "NF_CUR")
MODES = OLD + NEW + CURRENT
SCENES = (*range(9000, 9005), *range(9100, 9115))
SEEDS = (0, 1, 2)
PLAN = Path(__file__).with_name("analysis_plan.md")
RESULTS = Path(__file__).resolve().parents[3] / "docs/results"
PAPER = "paper_nf_20261229_210100"
ADAPTIVE = "adaptive_20261229_013742"
ANALYSIS_SEED = 20261229
DRAWS = 10_000
BASELINE = "c9a37c55810116ac5284dec0be8b436d319578cc"
PARAMS = {"V": 23203977, "D": 24190218, "NF": 24124170}
CASES = {("NF", 1, 9106, t) for t in (52, 72, 120, 152)} | {("NF", 1, 9104, t) for t in (52, 64)}


def parent(mode):
    check(mode in MODES, f"unexpected mode {mode}")
    return mode.partition("_")[0]


def queue(scene):
    check(scene in SCENES, f"unknown scene {scene}")
    return "T1" if scene < 9100 else "T2"


def key(r):
    return r["mode"], int(r["seed"]), int(r["scene"])


def request_key(r):
    return (*key(r), int(r["t"]))


def ident(k):
    mode, seed, scene = k
    check(mode in MODES and seed in SEEDS, f"unexpected key {k}")
    return dict(task=TASK, mode=mode, seed=seed, scene=scene, queue=queue(scene))


def optional(v):
    return None if v in ("", "N/A", None) else int(v)


def ints(s):
    return [] if not s else [int(i) for i in s.split("|")]


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def write(path, records, fields=None):
    """Deterministic CSV including a header for empty tables."""
    records = iter(records)
    first = next(records, None)
    check(first is not None or fields is not None, f"empty table {path.name}")
    with path.open("xb") as raw:
        stream = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields or list(first), lineterminator="\n")
            writer.writeheader()
            if first is not None:
                writer.writerow(first)
            writer.writerows(records)


def under(root, relative):
    path = (root / relative).resolve()
    check(not Path(relative).is_absolute() and root.resolve() in path.parents, "path outside evidence bundle")
    return path


def verify_sums(root, expected=None, names=None):
    manifest = root / "SHA256SUMS"
    if expected is not None:
        check(digest(manifest) == expected, f"manifest changed at {root.name}")
    else:
        check(checksums(root / "READY") == {"SHA256SUMS": digest(manifest)}, f"unsealed {root.name}")
    signed = checksums(manifest)
    for name in names if names is not None else signed:
        check(name in signed and digest(under(root, name)) == signed[name], f"changed {name}")
    return signed


def seal(out):
    files = sorted(p for p in out.rglob("*") if p.is_file())
    manifest = out / "SHA256SUMS"
    with manifest.open("x") as f:
        for path in files:
            f.write(f"{digest(path)}  {path.relative_to(out).as_posix()}\n")
    with (out / "READY").open("x") as f:
        f.write(f"{digest(manifest)}  SHA256SUMS\n")


def new_output(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    return out


def fraction(num, den):
    return dict(num=num, den=den, pct=100.0 * num / den if den else None)


def long_indices(t):
    return [max(0, t - age) for age in range(31, 0, -2)]


def short_indices(t):
    return [max(0, i) for i in range(t - 16, t)]
