"""Synchronized CPU movie for one U1 scene and training seed, plus reset differences."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from adaptive_lab_archive import HZ, MODES, publish
from adaptive_lab_score import verify_episode
from audit_univtac_vt import decode, load
from casr_movie import AMBER, AQUA, GREEN, Movie, fit, lines, verify
from tacmind_rollout import require
from univtac_data import EXEC, SEEDS
from report_univtac import rotation


def pane(archive, row, t):
    """Do not extrapolate or replay pixels past termination."""
    n, mode = row["steps"], row["mode"]
    color = AQUA if t < n else GREEN if row["success"] else AMBER
    if t > n:
        return lines(800, 316, [(mode, color), f'{row["reason"]} at state {n}   /   {n/HZ:.3f} s',
                                "Recording ended"], 24)
    phase = "reset" if t == 0 else f"command {t-1}   /   plan {((t-1)//EXEC)*EXEC}"
    status = row["reason"] if t == n else "running"
    heading = lines(800, 46, [(f"{mode}       {phase}       {status}", color)], 21)
    head, wrist, left, right = decode(archive, t)
    fingers = np.hstack((fit(left, 160, 90), fit(right, 160, 90)))
    side = np.vstack((fit(wrist, 320, 180), fingers))
    return np.vstack((heading, np.hstack((head, side))))


def pair(a, b, x, y):
    k = min(len(x["t"]), len(y["t"]))
    np.testing.assert_array_equal(x["t"][:k], y["t"][:k])
    np.testing.assert_array_equal(x["noise"][:k], y["noise"][:k])
    delta = y["q"][0].astype(float) - x["q"][0]
    d = dict(a=a, b=b, matched_draws=k, arm_max_mrad=float(abs(delta[:7]).max()*1000),
             arm_norm_mrad=float(np.linalg.norm(delta[:7])*1000), finger_max_um=float(abs(delta[7:]).max()*1e6))
    for name in ("item", "ee", "green", "orange"):
        pa, pb = x[name][0].astype(float), y[name][0].astype(float)
        d[name+"_mm"] = float(np.linalg.norm(pb[:3]-pa[:3])*1000)
        rot = rotation(pa[3:]).T @ rotation(pb[3:])
        d[name+"_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2, -1, 1))))
    return d


def render(root, seed, scene, modes, path):
    require(len(set(modes)) == len(modes) and len(modes) in (2, 4) and set(modes) <= set(MODES)
            and seed in range(3) and scene in SEEDS, "expected a unique pair or the four U1 modes")
    require(path.suffix == ".mp4" and not path.exists() and not path.with_suffix(".json").exists(),
            "comparison path already occupied or not mp4")
    path.parent.mkdir(exist_ok=True, parents=True)
    rows, traces, archives = {}, {}, {}
    with ExitStack() as stack:
        for mode in modes:
            folder = root / f"{mode}_s{seed}" / str(scene)
            row = verify_episode(folder)
            require((row["mode"], row["seed"], row["scene"]) == (mode, seed, scene),
                    "incorrect comparison identity")
            rows[mode] = row
            traces[mode] = load(folder / "trajectory.npz")
            archives[mode] = stack.enter_context(ZipFile(folder / "rgb.zip"))
        pairs = [pair(a, b, traces[a], traces[b]) for a, b in combinations(modes, 2)]
        row = rows[modes[0]]
        n = max(r["steps"] for r in rows.values())
        with Movie(path, fps=HZ, threads=1) as movie:
            for t in range(n+1):
                title = lines(1600, 54, [
                    f'UniVTAC   /   {scene}    seed {seed}      {row["choice"]} to {row["goal"]}'
                    f'       state {t}    {t/HZ:.3f} s       Head   /   Wrist   /   Left and right markers'], 22)
                panes = [pane(archives[m], rows[m], t) for m in modes]
                movie.frame(np.vstack([title] + [np.hstack(panes[i:i+2]) for i in range(0, len(panes), 2)]))
    report = dict(seed=seed, scene=scene, modes=modes, pairs=pairs, sources=rows,
                  video=verify(path, expected=n+1, fps=HZ, skip_top=54))
    publish(path.with_suffix(".json"), report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="rollout/univtac_grasp_classify")
    p.add_argument("--scene", type=int, choices=SEEDS, default=8801)
    p.add_argument("--seed", type=int, choices=range(3), required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--video", type=Path, required=True)
    args = p.parse_args()
    result = render(args.root, args.seed, args.scene, args.modes, args.video)
    print(json.dumps(result["video"], indent=2))


if __name__ == "__main__":
    main()
