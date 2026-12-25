"""Cross-check published CSV/PNG artifacts directly against the saved NumPy blocks, without torch."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from statistics import quantiles

import numpy as np
from PIL import Image

from campaign_shared_plan import read, sha
from s3_campaign_contract import LABELS, MODES, PAD, SCENES, require


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def keyed(rows, *fields):
    values = {tuple(r[k] for k in fields): r for r in rows}
    require(len(values) == len(rows), f"duplicate CSV keys {fields}")
    return values


def check_exports(tables, figures, records, inputs):
    checks = read(tables / "checks.json")
    plots = read(figures / "figures.json")
    require(plots["tables_sha256"] == sha(tables / "checks.json") and plots["dpi"] == 300,
            "plots and tables differ")
    for path, info in ((tables, checks), (figures, plots)):
        for f, h in info["files"].items():
            require(sha(path / f) == h, f"modified file {f}")
    for f in ("initial_actions.png", "noise_distribution.png"):
        with Image.open(figures / f) as im:
            im.load()
            require(im.size == (4200, 2430) and round(im.info["dpi"][0]) == 300, "bad image")
    draws = csv_rows(tables / "noise_draws.csv")
    require(csv_rows(tables / "initial_actions.csv") == [r for r in draws if r["draw"] == "0"],
            "draw zero not identical")
    rows = keyed(draws, "mode", "scene", "draw")
    steps = keyed(csv_rows(tables / "initial_steps.csv"), "mode", "scene", "k")
    summary = keyed(csv_rows(tables / "noise_summary.csv"), "mode", "scene")
    require((len(rows), len(steps), len(summary)) == (480, 240, 15), "wrong table sizes")
    arm = [f"j{i}_rad" for i in range(1, 8)] + ["f1_m"]
    noises = {}
    for s in SCENES:
        src = inputs / f"b_s3_{s}_vision_000.npz"
        phash = sha(src)
        goal = PAD[LABELS[s]]
        with np.load(src) as f:
            q0, original, logged = f["state"][0], f["eps"], f["physical"]
        for m in MODES:
            sample = []
            for d in range(32):
                r = rows[m, str(s), str(d)]
                path = records / "blocks" / f"{m}_{s}_{d:02d}" / "result.npz"
                require(r["packet_sha256"] == phash and r["result_sha256"] == sha(path)
                        and r["goal"] == goal and path == records / r["result_file"], "wrong result reference")
                with np.load(path) as z:
                    block, eps = z["physical"], z["eps"]
                    np.testing.assert_array_equal(z["prefix"], block[:8])
                np.testing.assert_array_equal(noises.setdefault((s, d), eps), eps)
                require(hashlib.sha256(eps.tobytes()).hexdigest() == r["eps_sha256"], "wrong noise hash")
                if d == 0:
                    np.testing.assert_array_equal(eps, original)
                    if m == "vision":
                        np.testing.assert_array_equal(block, logged)
                    for i, actual in enumerate(block, start=1):
                        step = steps[m, str(s), str(i)]
                        np.testing.assert_array_equal(np.array([step[k] for k in arm], dtype="f"), actual)
                        require(step["draw"] == "0" and int(step["in_prefix"]) == int(i <= 8), "wrong prefix")
                offsets = (block.astype(float)-q0) * np.array([1e3]*7 + [1e6])
                for k in (8, 16):
                    np.testing.assert_array_equal(offsets[k-1, [0, 6, 7]],
                        [float(r[f"{key}_{k}"]) for key in ("dj1_mrad", "dj7_mrad", "df1_um")])
                    score = offsets[k-1, 6]
                    label = "undetermined" if abs(score) <= 1 else ("green" if score > 0 else "orange")
                    require(label == r[f"direction_{k}"], "direction mismatch")
                require(int(r["target_match_8"]) == int(goal == r["direction_8"]), "wrong target match")
                sample.append(offsets[7, 6])
            a = summary[m, str(s)]
            np.testing.assert_allclose(quantiles(sample, n=4, method="inclusive"),
                [float(a[k+"_mrad"]) for k in ("q1", "median", "q3")], rtol=0, atol=1e-12)
            x = np.array(sample)
            for side, n in (("green", (x > 1).sum()), ("orange", (x < -1).sum()),
                            ("undetermined", (abs(x) <= 1).sum())):
                require((int(a[side+"_count"]), float(a[side+"_rate"])) == (n, n/32), "count mismatch")
            require(a["target_count"] == a[goal+"_count"] and a["target_rate"] == a[goal+"_rate"],
                    "target summary mismatch")
    print("CHECKED 480 blocks, 160 paired noises, 15 original draws, 240 steps, 15 summaries, 2 figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("tables", "figures", "records", "inputs"):
        parser.add_argument("--"+field, type=Path, required=True)
    check_exports(**vars(parser.parse_args()))
