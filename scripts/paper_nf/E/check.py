"""Independent CPU recomputation from private projected tensors and exported CSVs."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts.adaptive_plan import read, require, sha
from .evidence import SELECTION, TICKS, verified


def check_bundle(folder):
    path = folder / "manifest.json"
    require(sha(path) == (folder / "READY").read_text().strip(), "changed manifest")
    data = read(path)
    require(data["selection_sha256"] == SELECTION and all(sha(folder / k) == v
            for k, v in data["files"].items()), "wrong inputs or changed data")
    return data


def check(tables, heads, projections):
    summary = check_bundle(tables)
    check_bundle(heads)
    require((projections / "READY").is_file(), "incomplete controller results")
    max_w = max_y = max_mean = 0.
    count = 0
    with gzip.open(heads / "heads.csv.gz", "rt") as hf, gzip.open(tables / "attention.csv.gz", "rt") as tf:
        individual, averaged = csv.DictReader(hf), csv.DictReader(tf)
        for scene, ticks in TICKS.items():
            folder = projections / str(scene)
            meta = verified(folder, "NF projections")
            for t in ticks:
                rows = [next(averaged) for _ in range(320)]
                per_head = [next(individual) for _ in range(8 * 320)]
                for group in (rows, per_head):
                    for i, r in enumerate(group):
                        require(r["key"] == meta["key"] and int(r["request_t"]) == t
                                and int(r.get("head", 0)) == i // 320
                                and int(r["call"]) == i // 16 % 20 and int(r["action"]) == i % 16,
                                "misaligned CSV")
                name = f"t{t:03}.npz"
                require(name in meta["files"], "unlisted trace")
                with np.load(folder / name, allow_pickle=False) as x:
                    gates = np.array([[r["gq"], r["gh"]] for r in rows], dtype=np.float32)
                    np.testing.assert_array_equal(gates.reshape(20, 16, 2), x["gates"][:, :, 1:])
                    for branch, size in (("touch", 16), ("current", 32), ("history", 64)):
                        q, k, v, actual = (torch.as_tensor(x[branch + "_" + key], dtype=torch.float64)
                                           .view(20, -1, 8, 64) for key in ("q", "k", "v", "out"))
                        w = (torch.einsum("tahd,tkhd->htak", q, k) * .125).softmax(dim=-1)
                        y = torch.einsum("htak,tkhd->tahd", w, v)
                        columns = [f"{branch}_{i}" for i in range(size)]
                        values, means = (np.array([[r[k] for k in columns] for r in group], dtype=float)
                                         for group in (per_head, rows))
                        values = values.reshape(8, 20, 16, size)
                        max_w = max(max_w, float(abs(w.numpy() - values).max()))
                        max_mean = max(max_mean, float(abs(means - values.mean(0).reshape(320, size)).max()))
                        max_y = max(max_y, float((y - actual).abs().max()))
                        count += w.numel()
        require(next(averaged, None) is None and next(individual, None) is None, "extra rows")
    require(max_w < 1e-12 and max_mean < 1e-12 and abs(max_y - summary["max_abs"]) < 1e-12
            and max_y < 5e-5 and count == 1720320, "independent readout mismatch")
    return dict(weights=count, max_weight_error=max_w, max_mean_error=max_mean,
                max_native_sdpa_error=max_y, gate_pairs=1920)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tables", "heads", "projections"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.tables, args.heads, args.projections), indent=2))
