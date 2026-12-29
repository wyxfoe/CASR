"""Reuse the six E exports, their published identities and original M projections."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import require, sha
from scripts.paper_nf.E import evidence as old
from scripts.paper_nf.E.attention import validate_trace
from .schedule import REUSE, csv_rows, verified
from .trace import distributions

HEADS = "4d850c1579d0e6ebba060aeea76f2aac97919cfdbb54302508319c4064fb889d"
TABLES = "b637b6618023891d11c0be45d85802f7e907bca3e457848d89022f9bd75a489e"
PROJECTIONS = {9104: "e99b74c1c35e963b26711ffa931ce348b934a7773b3e546fceaa1ded19cb0960",
               9106: "ba8cf02e8906f2b473d00dd3e4cc9dfde0a4c970f00da53b5e59b7ce742ca08b"}


def _heads(path, source):
    """Read the original indexed probabilities. Keep only the issued prefix."""
    data = {k: np.full((20, 8, 4, sum(old.BRANCHES.values())), np.nan) for k in source}
    times = {k: np.full((20, 8, 4), np.nan) for k in source}
    columns = [f"{b}_{i}" for b, size in old.BRANCHES.items() for i in range(size)]
    with gzip.open(path, "rt", newline="") as f:
        rows = csv.reader(f)
        require(next(rows) == ["key", "request_t", "head", "call", "tau", "action", *columns],
                "old head layout")
        for key, tick, head, call, tau, action, *values in rows:
            j = int(action)
            if j >= 4:
                continue
            pair = key, int(tick)
            at = int(call), int(head), j
            require(np.isnan(times[pair][at]), "repeated old head")
            times[pair][at] = float(tau)
            data[pair][at] = values
    for pair in source:
        require(np.isfinite(data[pair]).all(), "incomplete old probabilities")
    return data, times


def load(root):
    probe = Path(old.__file__).with_name("probe.py")
    for name, digest in (("heads", HEADS), ("tables", TABLES)):
        require(sha(root / "E" / name / "manifest.json") == digest, "different E exports")
    verified(root / "E/heads", dict(kind="NF individual heads", selection_sha256=old.SELECTION))
    verified(root / "E/tables", dict(kind="NF attention tables", requests=6, probe_sha256=sha(probe),
                                    actions_exact=768, gates_exact_including_sentinel=5760,
                                    noise_exact=768, inputs_exact=24, selection_sha256=old.SELECTION))
    source = {(r["key"], int(r["request_t"])): r for r in csv_rows(root / "E/tables/sources.csv")}
    data, times = _heads(root / "E/heads/heads.csv.gz", source)
    require((root / "M/projections/READY").is_file(), "incomplete old probe")
    results = {}
    for scene, digest in PROJECTIONS.items():
        folder = root / "E/probe/packets" / str(scene)
        traces = root / "M/projections" / str(scene)
        require(sha(traces / "manifest.json") == digest, "wrong old projections")
        src = old.verified(folder, "NF packets")
        meta = old.verified(traces, "NF projections")
        require(scene == meta["scene"] and meta["packets_sha256"] == sha(folder / "manifest.json")
                and all(meta[k] == v for k, v in src.items() if k not in ("kind", "files"))
                and meta["package_sha256"] == old.PACKAGE and meta["probe_sha256"] == sha(probe)
                and meta["device"] == "NVIDIA H200" and meta["precision"] == "high"
                and meta["torch"] == "2.7.0+cu126", "old deployment identity")
        for r, (_, archived) in zip(meta["requests"], old.packets(folder, src), strict=True):
            t, n = r["t"], r["executed"]
            pair = meta["key"], t
            row, file = source[pair], f"t{t:03d}.npz"
            require(("NF", 1, scene, t) in REUSE and n == 4 and int(row["scene"]) == scene
                    and row["packet_manifest_sha256"] == meta["packets_sha256"]
                    and row["projection_sha256"] == meta["files"][file]
                    and all(row[k + "_sha256"] == v for k, v in (r["inputs"] | r["outputs"]).items()),
                    "old request identity")
            with np.load(traces / file, allow_pickle=False) as z:
                x = dict(z)
            validate_trace(x, r, archived)
            require((times[pair] == x["tau"][:, None, None]).all(), "old head clock")
            sizes = np.cumsum(list(old.BRANCHES.values()))[:-1]
            weights = dict(zip(old.BRANCHES, np.split(data[pair], sizes, axis=-1), strict=True))
            maps = distributions(weights, x["gates"][:, :n], x["tau"])
            # Original probe.py checked target and noise bytewise before sealing.
            # Only gates and projections survive as separate copies in M.
            results[pair] = meta, r, x, maps
    require(len(results) == len(source) == 6, "old coverage")
    return results
