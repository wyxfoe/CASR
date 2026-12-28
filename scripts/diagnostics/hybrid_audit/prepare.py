"""Prepare only original train/validation windows. Stages never enter the policy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from archive import (EV, FR, PRIMARY, SECONDARY, TAU, TM, arrays, checksum,
                     load, require, save, sha, table)

FR_PHASES = {
    "draw": (("dropper_grasp", "bottle_arrival"), ("approach", "transfer", "at_bottle")),
    "dispense": (("over_gauze", "stand_release"), ("withdraw", "over_to_release", "released")),
    "cap": (("cap_grasp", "cap_release"), ("approach", "grasp_to_release", "released")),
    "gauze": (("gauze_grasp", "box_release"), ("approach", "grasp_to_release", "released")),
}


def stratify(ids, stages, limit, key):
    """One per episode per round, then rotate stages within episode without replacement."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
    pools = {}
    for ep in np.unique(ids[:, 0]):
        ii = np.flatnonzero(ids[:, 0] == ep)
        pools[ep] = [list(rng.permutation(ii[stages[ii] == k]))
                     for k in rng.permutation(np.unique(stages[ii]))]
    selected = []
    while pools and len(selected) < limit:
        for ep in rng.permutation(list(pools)):
            bins = pools[ep]
            bag = bins.pop()
            selected.append(bag.pop())
            if bag:
                bins.insert(0, bag)
            if not bins:
                del pools[ep]
            if len(selected) == limit:
                break
    require(len(set(selected)) == min(len(ids), limit), "bad selection")
    return np.sort(selected)


def tactile_groups(csv_path):
    by_ep = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["split"] not in ("train", "val"):
                continue
            key = row["episode"]
            require(row["pre_action"] == "1" and key.startswith("recog/07/"), "wrong force frame")
            flags = by_ep.setdefault(key, [])
            require(len(flags) == int(row["frame"]), key)
            # At least one gel-cap interaction in this observation's five 100 Hz ticks.
            flags.append(max(float(v) for k, v in row.items() if k.endswith("_gel_N")) > 0)
    groups = {}
    for key, flags in by_ep.items():
        idx = np.flatnonzero(flags)
        g = np.full(len(flags), "no_contact", dtype="U24")
        if len(idx):
            g[:idx[0]] = "before"
            g[idx[0]:idx[-1]+1] = "between"
            g[idx] = "contact"
            g[idx[-1]+1:] = "after"
        groups[key] = g
    return groups


def match_noise(task, ids):
    # scripts/eval_policy.window_seed(draw=0, window, "sample"), CPU default generator.
    import torch
    draws = []
    for ep, t in ids.tolist():
        key = ("recog/"+task[-2:], ep, t) if task.startswith("recog") else (f"ep{ep:03d}", t)
        raw = json.dumps((0, *key, "sample"), ensure_ascii=False).encode("utf-8")
        s = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
        draws.append(torch.randn(16, 8, generator=torch.Generator().manual_seed(s)))
    return torch.stack(draws).numpy()


def load_task(repo, out, task, force_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from fr3_subtasks import TASKS, layout
    from openvitac_fm import statistics

    folder = out/"shared"/task
    receipt = load(folder/"models.json")
    checksum(folder/"native.npz", receipt["native_sha"])
    manifest = receipt["models"]["hybrid_s0"]["manifest"]
    tac = task.startswith("recog")
    extra = {}
    if tac:
        bank = repo/TM/"cache_v1"/"recog"/task[-2:]
        if task == "recog07":
            force = tactile_groups(force_path)
            extra["contact_sha256"] = sha(force_path)
    else:
        bank = repo/FR/"features"
        index = load(repo/FR/"index.json")
        require(sha(repo/FR/"index.json") == manifest["index_sha256"], "FR3 index mismatch")
        sub = TASKS.index(task)
    checksum(bank/"complete.json", receipt["cache_sha"])
    files = load(bank/"complete.json")
    if tac:
        nt = files["ntrain"]
        require(nt == 80 and len(files["names"]) == 90 and files["action_offset"] == 0
                and files["offsets"] == [-6, -4, -2, 0], "unexpected Recog cohort")
        names = (files["names"][:nt], files["names"][nt:])
        sizes = [manifest[k] for k in ("train", "val")]
        extra.update(offsets=files["offsets"], action_offset=0)
    else:
        names = [index["split"][k] for k in ("train", "val")]
        sizes = [manifest[k]["windows"] for k in ("train", "val")]
        require(index["video_offsets"] == [-30, -20, -10, 0], "unexpected FR3 offsets")
        extra.update(offsets=index["video_offsets"], action_offset=1)
    require(not set(names[0]).intersection(names[1]), "train/val leak")
    batches, orig = [], {}
    for split, episodes in zip(("train", "val"), names):
        for name in episodes:
            if tac:
                ep = int(name.split("/")[-1])
                file = bank/f"{ep}.npz"
                digest = files["files"][file.name]
            else:
                ep = int(name[2:])
                record = index["records"][name]
                require(record["split"] == split, "partition mismatch")
                lut = layout(record)
                loc = np.flatnonzero(lut[:, 0] == sub)
                if not len(loc):
                    continue
                file = bank/(name+".npz")
                digest = files["files"][name]
            orig[file.name] = checksum(file, digest)
            with np.load(file, allow_pickle=False) as a:
                if tac:
                    c, y = a["cond"], a["y"]
                    loc = times = np.arange(len(c))
                    if task == "recog07":
                        require(len(force[name]) == len(c)+15, "nonaligned force duration")
                        stage = force[name][:len(c)]
                    else:
                        stage = np.array(["early", "middle", "late"])[3*times//len(times)]
                else:
                    np.testing.assert_array_equal(a["ids"], lut)
                    times = lut[loc, 1]
                    c, y = a["condition"][loc], a["target"][loc]
                    cuts, labels = FR_PHASES[task]
                    boundaries = [record["events"][k] for k in cuts]
                    stage = np.array(labels)[np.searchsorted(boundaries, times, side="right")]
                require(c.shape == (len(times), 36 if tac else 32) and
                        y.shape == (len(times), 16, 8) and np.isfinite(c).all()
                        and np.isfinite(y).all(), "invalid window")
                batches.append((file, loc, np.column_stack((np.full(len(times), ep), times)),
                                c, y, stage))
    ids, cond, y, phase = [np.concatenate([r[k] for r in batches]) for k in range(2, 6)]
    nt, nv = sizes
    require(len(ids) == nt+nv and len(np.unique(ids, axis=0)) == len(ids), "bad count")
    with np.load(folder/"native.npz") as a:
        np.testing.assert_array_equal(ids[nt:], a["ids"])
        np.testing.assert_array_equal(y[nt:], a["target"])
    norm = statistics(cond[:nt], y[:nt])
    dev = stratify(ids[nt:], phase[nt:], 192, task+"/val/v1")
    train = stratify(ids[:nt], phase[:nt], 128, task+"/train/v1")
    keep = np.r_[np.arange(nt, len(ids)), train]
    # Read video and touch only for trajectories with retained decisions.
    video = np.empty((len(keep), 64, 1024), np.float16)
    touch = np.empty((len(keep), 16, 512), np.float16)
    start = 0
    for file, loc, *_ in batches:
        ix = np.flatnonzero((keep >= start) & (keep < start + len(loc)))
        if len(ix):
            at = loc[keep[ix]-start]
            with np.load(file, allow_pickle=False) as a:
                for src, dest in [("full" if tac else "video", video), ("touch", touch)]:
                    val = a[src][at]
                    require(val.shape == dest[ix].shape and val.dtype == dest.dtype
                            and np.isfinite(val).all(), f"unmatched frozen tensor {file}")
                    dest[ix] = val
        start += len(loc)
    grad = np.zeros(len(keep), bool)
    grad[dev] = grad[nv:] = True
    rows = []
    for i, j in enumerate(keep):
        ep, t = map(int, ids[j])
        rows.append(dict(row=i, split="train" if i >= nv else "val",
                         episode=ep, t=t, phase=phase[j], gradient=int(grad[i])))
    table(folder/"windows.csv", rows)
    arrays(folder/"inputs.npz", ids=ids[keep], grad=grad, phase=phase[keep],
           y=y[keep], cond=cond[keep], z=match_noise(task, ids[keep]),
           nval=nv, **norm)
    arrays(folder/"features.npz", video=video, touch=touch)
    records = {f: sha(folder/f) for f in ("models.json", "inputs.npz", "features.npz", "windows.csv")}
    save(folder/"ready.json", dict(task=task, ntrain=nt, nval=nv, tau=TAU,
                                   files=records, sources=orig, **extra))
    print(task, nt, nv, len(dev), len(train), np.unique(phase[nt:], return_counts=True), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--force", type=Path)
    p.add_argument("tasks", nargs="+", choices=PRIMARY+SECONDARY)
    a = p.parse_args()
    for task in a.tasks:
        load_task(a.repo, a.out, task, a.force or a.repo/EV/"recog"/"tactile.csv")
