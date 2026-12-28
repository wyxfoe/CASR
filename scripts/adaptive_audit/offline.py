"""Offline validation in physical units. Only FR3 has expert A[t+1:t+17] here."""
from __future__ import annotations

from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import runpy

import numpy as np

from .core import FR3, TM, UNI, array_sha, check, matches, sha
from .paired import BOOT_SEED, RESAMPLES

BOUNDARIES = "c1ce1ff356ef776bac901e48cd2ad35955ca2b65f68b76d64a8e79e482e1fcee"


@lru_cache(maxsize=1)
def fr3_grids():
    """Reconstruct the original dit02 grids from public train/val boundary metadata."""
    root = Path(__file__).resolve().parents[2]
    path = root / "docs/results/casr_studies/data/boundaries.csv"
    check(sha(path) == BOUNDARIES, "changed FR3 segment table")
    split = runpy.run_path(str(root / "tacloop/splits.py"))["split_names"]
    train, val, _ = split([f"ep{k:03d}" for k in range(218)])
    membership = dict(train=train, val=val)
    grids = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            task, subset, name = r["task"], r["split"], r["episode"]
            check(task in FR3 and name in membership[subset], "unauthorized FR3 segment")
            if r["reason"] != "included":
                check(int(r["windows"]) == 0, "missing FR3 segment with windows")
                continue
            start, stop = int(r["start"]), int(r["stop"])
            times = range(31 + 8*((start+7)//8), stop-16, 8)
            check(len(times) == int(r["windows"]), "incorrect FR3 boundary")
            grids[task, subset].extend((int(name[2:]), t) for t in times)
    return {k: np.asarray(rows, np.int64) for k, rows in grids.items()}


def validate_ids(task, ids, target):
    check(len(np.unique(ids, axis=0)) == len(ids) and np.all(ids >= 0), "invalid validation IDs")
    stride = 8 if task in FR3 else 1
    if task in FR3:
        check(np.array_equal(ids, fr3_grids()[task, "val"]), "wrong FR3 validation index")
    else:
        episodes = np.unique(ids[:, 0])
        if task == UNI:
            check(episodes.tolist() == [13, 83], "wrong UniVTAC validation identities")
        if task == TM:
            check(len(episodes) == 10 and ids[0].tolist() == [1201007, 0], "wrong Recog validation IDs")
        for ep in episodes:
            t = ids[ids[:, 0] == ep, 1]
            check(np.array_equal(t, np.arange(len(t))), "incomplete validation trajectory")
    same = ids[:-1, 0] == ids[1:, 0]
    check(np.all(np.diff(ids[:, 1])[same] == stride) and
          np.array_equal(target[:-1, stride:][same], target[1:, :-stride][same]),
          "overlapping target commands disagree")


def sufficient(err):
    arm, grip = err[..., :7], err[..., 7]
    return dict(joint_sse_rad2=float(np.square(arm).sum()), joint_n=arm.size,
                gripper_sse=float(np.square(grip).sum()), gripper_n=grip.size)


def pool(rows):
    s = {k: sum(r[k] for r in rows) for k in ("joint_sse_rad2", "joint_n", "gripper_sse", "gripper_n")}
    return dict(**s, joint_rmse_mrad=1000*np.sqrt(s["joint_sse_rad2"]/s["joint_n"]),
                gripper_rmse=np.sqrt(s["gripper_sse"]/s["gripper_n"]))


def distribution(err):
    # Absolute scalar errors over all draws, windows and horizon slots.
    values = {}
    for name, data in (("joint_mrad", abs(err[..., :7])*1000), ("gripper", abs(err[..., 7]))):
        for q, value in zip((50, 90, 95, 99), np.percentile(data, [50, 90, 95, 99])):
            values[f"{name}_abs_p{q}"] = float(value)
        values[name+"_mae"] = float(data.mean())
    for j in range(7):
        values[f"j{j+1}_rmse_mrad"] = 1000*np.sqrt(np.mean(np.square(err[..., j])))
    return values


def evaluate(arrays, ref, task, mode, seed, nval):
    ids, target, pred = (arrays[k] for k in ("ids", "target", "pred"))
    check(nval > 0 and ids.shape == (nval, 2) and ids.dtype == np.int64 and
          pred.shape == (4, nval, 16, 8) and target.shape == (nval, 16, 8) and
          pred.dtype == target.dtype == np.float32 and np.isfinite(pred).all() and
          np.isfinite(target).all(), "validation array contract")
    validate_ids(task, ids, target)
    err = pred.astype(np.float64)-target
    metrics = pool([sufficient(err)])
    matches(ref, dict(windows=nval, draws=4, action_elements=err.size,
                      joint_rmse_mrad=float(metrics["joint_rmse_mrad"]),
                      gripper_rmse=float(metrics["gripper_rmse"])), "eval_val.json")
    details = []
    if task in FR3:
        for ep in np.unique(ids[:, 0]):
            part = err[:, ids[:, 0] == ep]
            details.append(dict(task=task, mode=mode, seed=seed, episode=int(ep), windows=part.shape[1],
                                draws=4, **pool([sufficient(part)]), **distribution(part)))
        metrics.update(distribution(err))
    metrics.update(ids_sha256=array_sha(ids), target_sha256=array_sha(target),
                   pred_sha256=array_sha(pred), demos=len(np.unique(ids[:, 0])))
    return metrics, details


def contrasts(rows):
    """Paired trajectory resampling. Keep all matched seeds and windows of every drawn demo."""
    result = []
    for task in FR3:
        by = defaultdict(dict)
        for r in rows:
            if r["task"] == task:
                key = r["episode"], r["seed"]
                check(key not in by[r["mode"]], "duplicate demonstration")
                by[r["mode"]][key] = r
        for other in ("D", "V", "IS"):
            cells = sorted(by["Full"].keys() & by[other].keys())
            if not cells:
                continue
            episodes = sorted({e for e, s in cells})
            seeds = sorted({s for e, s in cells})
            check(len(cells) == len(episodes)*len(seeds), "incomplete paired FR3 seed")
            idx = np.random.default_rng(BOOT_SEED).integers(len(episodes), size=(RESAMPLES, len(episodes)))
            for metric, numerator, denominator, scale in (
                    ("joint_rmse_mrad", "joint_sse_rad2", "joint_n", 1000),
                    ("gripper_rmse", "gripper_sse", "gripper_n", 1)):
                def totals(mode, field):
                    return np.array([sum(by[mode][e, s][field] for s in seeds) for e in episodes])
                count = totals("Full", denominator)
                check(np.array_equal(count, totals(other, denominator)), "FR3 denominators differ")
                a, b = totals("Full", numerator), totals(other, numerator)
                def diff(x, y, n):
                    return scale*(np.sqrt(x/n) - np.sqrt(y/n))
                delta = diff(a.sum(), b.sum(), count.sum())
                draws = diff(a[idx].sum(1), b[idx].sum(1), count[idx].sum(1))
                lo, hi = np.percentile(draws, [2.5, 97.5]) if len(episodes) > 1 else (None, None)
                result.append(dict(task=task, contrast="Full-"+other, metric=metric, seeds=seeds,
                                   demos=len(episodes), delta=delta, ci95_low=lo, ci95_high=hi,
                                   improved_demos=int((a < b).sum()), tied_demos=int((a == b).sum()),
                                   worse_demos=int((a > b).sum())))
    return result


def fr3_tables(rows):
    groups = defaultdict(list)
    for r in rows:
        for seed in (r["seed"], "all"):
            groups[r["task"], r["mode"], seed].append(r)
    summary, independent = [], []
    for (task, mode, seed), group in groups.items():
        by_demo = defaultdict(list)
        for r in group:
            by_demo[r["episode"]].append(r)
        demos = [dict(task=task, mode=mode, episode=ep, seeds=len(items),
                      windows=items[0]["windows"], **pool(items)) for ep, items in sorted(by_demo.items())]
        if seed == "all":
            independent.extend(demos)
        dist = {}
        for field in ("joint_rmse_mrad", "gripper_rmse"):
            x = [r[field] for r in demos]
            dist[field+"_equal_demo_mean"] = np.mean(x)
            dist[field+"_demo_p50"], dist[field+"_demo_p95"] = np.percentile(x, [50, 95])
        summary.append(dict(task=task, mode=mode, seed=seed, seeds=len({r["seed"] for r in group}),
                            demos=len(by_demo), seed_windows=sum(r["windows"] for r in group),
                            **pool(group), **dist))
    return dict(fr3_demo=rows, fr3_independent=independent, fr3_summary=summary, fr3_paired=contrasts(rows))
