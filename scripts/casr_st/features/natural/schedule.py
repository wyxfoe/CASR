"""Join D's sealed request schedule to the original development receipts."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import tempfile

import numpy as np

from scripts.adaptive_plan import encoded, read, require, sha
from scripts.paper_nf.E.evidence import (INPUTS, OUTPUTS, REVISION, RUN, TICKS, verify, verify_list)
from scripts.paper_nf.E.prepare import PUBLIC

SCHEDULE = "a055fc97db0b9ed81b9a31c8d935a883f3a103a14b29aca4a6fea7b1b3fb5912"
PUBLIC_ROOT = Path(__file__).resolve().parents[4] / "docs/results" / RUN
MODES = ("NF", "V", "D")
REUSE = {("NF", 1, scene, t) for scene, ticks in TICKS.items() for t in ticks}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def identity(r):
    return r["mode"], int(r["seed"]), int(r["scene"])


def schedule(path):
    require(sha(path / "SHA256SUMS") == SCHEDULE and
            (path / "READY").read_text().strip() == SCHEDULE + "  SHA256SUMS",
            "expected D schedule01")
    verify_list(path, "SHA256SUMS")
    events = defaultdict(list)
    for r in csv_rows(path / "event_selection.csv"):
        if r["status"] == "eligible":
            events[r["key"], r["t"]].append(r["event"])
    groups = defaultdict(list)
    reused = set()
    for r in csv_rows(path / "replay_requests.csv"):
        mode, seed, scene = identity(r)
        t, count = int(r["t"]), int(r["executed"])
        old = (mode, seed, scene, t) in REUSE
        require(r["task"] == "recog07" and mode in MODES and seed in (0, 1, 2)
                and 0 < t < 552 and t % 4 == 0 and 1 <= count <= 4
                and r["events"].split("|") == events.pop((r["key"], r["t"]), [])
                and r["source"] == ("reuse_example" if old else "natural_replay")
                and list(map(int, r["history_source_indices"].split("|"))) ==
                [max(t-i, 0) for i in range(31, 0, -2)], "inconsistent schedule " + r["key"])
        if old:
            reused.add((mode, seed, scene, t))
        groups[r["key"]].append(r)
    require(not events and reused == REUSE and len(groups) == 179 and
            Counter(r["mode"] for rows in groups.values() for r in rows) ==
            {"NF": 278, "V": 317, "D": 281}, "schedule coverage")
    return dict(groups)


def catalog(public, groups):
    names = ("models", "deployment", "episodes", "archive_index")
    require(sha(public / "SHA256SUMS") == PUBLIC, "expected sealed Adaptive tables")
    verify_list(public, "SHA256SUMS", [f"data/{k}.csv" for k in names])
    tables = {}
    for name in names:
        rows = csv_rows(public / "data" / (name + ".csv"))
        tables[name] = {(r["mode"], int(r["seed"])) if name in ("models", "deployment") else identity(r): r
                        for r in rows if r["task"] == "recog07" and r["mode"] in MODES}
    result = {}
    for key, rows in groups.items():
        model = mode, seed = identity(rows[0])[:2]
        episode = identity(rows[0])
        scene = episode[2]
        m, d = tables["models"][model], tables["deployment"][model]
        e, a = tables["episodes"][episode], tables["archive_index"][episode]
        require(a["key"] == key and a["receipt_sha256"] == e["receipt_sha256"]
                and a["checkpoint_sha256"] == e["checkpoint_sha256"] == m["checkpoint_sha256"]
                and m["updates"] == "8000" and d["status"] == "valid"
                and e["revision"] == d["revision"] == REVISION
                and a["steps"] == e["steps"] and a["success"] == e["success"]
                and a["archive"] == f"evidence/recog07/{mode}_s{seed}/{scene}.tar.zst",
                "wrong model or episode " + key)
        for r in rows:
            require(identity(r) == episode and r["queue"] == e["queue"] == a["group"]
                    and all(r[k] == a[k] for k in ("checkpoint_sha256", "archive", "archive_sha256",
                                                  "receipt_sha256"))
                    and int(r["executed"]) == min(4, int(e["steps"]) - int(r["t"])),
                    "request identity or prefix mismatch " + key)
        result[key] = dict(key=key, task="recog07", mode=mode, seed=seed, scene=scene, run=RUN,
                           queue=e["queue"], revision=REVISION, steps=int(e["steps"]),
                           schedule_sha256=SCHEDULE, receipt_sha256=e["receipt_sha256"],
                           archive_sha256=a["archive_sha256"], checkpoint_sha256=m["checkpoint_sha256"],
                           config_hash=e["config_hash"], train_config_hash=m["config_hash"],
                           cache_sha256=m["cache_sha256"], deploy_sha256=d["sha256"],
                           train_receipt_sha256=m["receipt_sha256"], trajectory_sha256=e["trajectory_sha256"])
    return result


def options(parser):
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--public", type=Path, default=PUBLIC_ROOT, help="Adaptive results directory")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--keys", nargs="+", help="optional episode keys, e.g. T_353")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)


def selection(args):
    groups = schedule(args.schedule)
    index = catalog(args.public, groups)
    keys = sorted((k for k, m in index.items() if m["mode"] in args.modes),
                  key=lambda k: (MODES.index(index[k]["mode"]), index[k]["seed"], index[k]["scene"]))
    if args.keys:
        require(set(args.keys) <= set(keys), "unknown episode or mode")
        keys = [k for k in keys if k in args.keys]
    require(0 <= args.shard < args.shards <= len(keys), "invalid shard count or id")
    return [(index[k], groups[k]) for k in keys[args.shard::args.shards]]


@contextmanager
def publish(folder, meta):
    """One atomic directory per unit. Leave completed siblings untouched."""
    require(not folder.exists() and not folder.is_symlink(), "occupied output " + str(folder))
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="." + folder.name + "-") as name:
        work = Path(name)
        yield work
        hashes = {p.name: sha(p) for p in sorted(work.iterdir())}
        (work / "manifest.json").write_bytes(encoded(dict(meta, files=hashes)))
        (work / "READY").write_text(sha(work / "manifest.json") + "\n")
        os.rename(work, folder)


def verified(folder, expected):
    path = folder / "manifest.json"
    require(not folder.is_symlink() and (folder / "READY").read_text().strip() == sha(path),
            "unsealed or changed manifest " + str(folder))
    meta = read(path)
    require(all(meta[k] == v for k, v in expected.items()), "wrong identity " + str(folder))
    for name, digest in meta["files"].items():
        require(Path(name).name == name and not (folder / name).is_symlink()
                and sha(folder / name) == digest, "changed payload " + name)
    return meta


def selected(rows):
    new = []
    for r in rows:
        reuse = (*identity(r), int(r["t"])) in REUSE
        require(r["source"] == ("reuse_example" if reuse else "natural_replay"), "wrong reuse key")
        if not reuse:
            new.append(r)
    return new


def inputs(mode):
    return {k: v for k, v in INPUTS.items() if k != "touch" or mode != "V"}


def packets(folder, identity_fields, rows):
    """A sealed packet group contains precisely the new requests, never the old six."""
    meta = verified(folder, dict(identity_fields, kind="natural_packets"))
    planned = selected(rows)
    names = {f"t{int(r['t']):03d}.npz" for r in planned}
    require(set(meta["files"]) == names and len(meta["requests"]) == len(planned)
            and meta["reused_ticks"] == [int(r["t"]) for r in rows if r["source"] == "reuse_example"],
            "packet set")
    for row, rec in zip(planned, meta["requests"], strict=True):
        t = int(row["t"])
        require((*identity(row), t) not in REUSE and rec["t"] == t
                and rec["executed"] == int(row["executed"]) and rec["events"] == row["events"]
                and rec["history"] == list(map(int, row["history_source_indices"].split("|")))
                and rec["touch"] == [max(i, 0) for i in range(t-31, t+1)], "wrong packet source")
        with np.load(folder / f"t{t:03d}.npz", allow_pickle=False) as z:
            spec = inputs(row["mode"])
            require(set(z.files) == set(spec) | set(OUTPUTS), "packet schema")
            data = dict(z)
        verify(data, spec, rec["inputs"])
        verify(data, OUTPUTS, rec["outputs"])
        require(data["length"] == min(t, 31), "wrong history length")
        yield rec, {k: data[k] for k in spec}, {k: data[k] for k in OUTPUTS}
