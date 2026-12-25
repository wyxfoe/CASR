"""Reconstruct training ranges only from named training files in sealed ledgers."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from ovtm_audit_io import BOUNDARY, FM_DATA, OV, SORT, TASKS, TM, check, read, rows, sha, write

TRAIN_SHA = "91fc71b768d07e2d200f6845c9d577ffde75f98371ae177311e71bb351356ed5"


def condition(q, ov=False):
    state = np.array(q, dtype="f", copy=True)
    if ov:
        # The worker passes a numpy scalar through sim_state on each observation.
        state[:, 7] = [np.clip(x/.04, 0., 1.) for x in state[:, 7]]
    t = np.arange(len(state))
    return np.column_stack([state]+[state-state[np.maximum(t-i, 0)] for i in (1, 4, 8)])


def reference(root):
    path = root / BOUNDARY / "training_reference/training.json"
    sha(path, TRAIN_SHA)
    return {k: {a: np.asarray(v, "f") if isinstance(v, list) else v for a, v in ref.items()}
            for k, ref in read(path).items() if k in TASKS}


def demonstrations(root, task, records):
    ov = task in SORT
    if ov:
        folder = root / OV / task
        ids = read(folder/"manifest.json")["split"]["train"]
        lookup = {key: (folder/(key+".npz"), r["sha256"]) for key, r in read(folder/"complete.json").items()}
    else:
        import h5py
        folder = root/TM/"hdf5"/task
        ids = read(folder/"verified.json")["split"]["train"]
        lookup = {task+"/"+str(e["seed"]): (folder/e["file"], e["sha256"])
                  for e in read(folder/"collection.json")["episodes"]}
    check(len(ids) == (16 if ov else 80) and ids == [r["episode"] for r in records], task)
    for r in records:
        p, digest = lookup[r["episode"]]
        check(p == root/r["file"] and sha(p, digest) == r["sha256"], p)
        if ov:
            with np.load(p) as z:
                q, y = z["state"], z["target"]
                np.testing.assert_array_equal(z["commands"][z["ticks"][:, 1]-1], y)
                np.testing.assert_array_equal(q[1:], z["post"][:-1])
            y[:, 7] /= .04
        else:
            import json
            with h5py.File(p) as f:
                meta = json.loads(f["data"].attrs["env_args"])
                j = meta["joint_action"]
                check(j["observations"] == "pre-action" and j["state_names"][:7] == j["arm_joint_names"]
                      and abs(meta["control_dt"]-.05) < 1e-8, p)
                q = f["data/demo_0/obs/joint_pos"][:].astype("f")
                y = f["data/demo_0/actions"][:].astype("f")
                y[:, :7] = y[:, :7]*np.array(j["arm_scale"], "f")+np.array(j["arm_offset"], "f")
        check(len(q) == len(y) and len(q)-15 == int(r["windows"]), p)
        yield condition(q, ov)[:-15], y[np.arange(len(y)-15)[:, None]+np.arange(16)], q, y


def verify(root):
    os.environ.setdefault("HDF5_PLUGIN_PATH", str(root/TM/"deps/hdf5plugin/plugins"))
    source = rows(root/BOUNDARY/"training_reference/training_sources.csv")
    hist = rows(FM_DATA/"fm_channels.csv")
    refs = reference(root)
    norms, summary = [], []
    for t in TASKS:
        ref = refs[t]
        raw = list(demonstrations(root, t, [r for r in source if r["task"] == t]))
        c = np.concatenate([r[0] for r in raw])
        y = np.concatenate([r[1] for r in raw]).reshape(-1, 8)
        hist_t = [r for r in hist if r["task"] == t]
        check(len(hist_t) == c.shape[1] and len(c) == ref["windows"], t)
        for name, x in (("c", c), ("y", y)):
            mean = x.mean(0, dtype="d").astype("f")
            scale = np.maximum(1e-5, x.std(0, dtype="d")).astype("f")
            for key, value in (("m", mean), ("s", scale), ("_min", x.min(0)), ("_max", x.max(0))):
                np.testing.assert_array_equal(ref[name+key], value, err_msg=t+name+key)
            peak = abs((x-mean)/scale).max(0)
            if name == "c":
                np.testing.assert_array_equal(peak, ref["peak"])
                np.testing.assert_allclose(peak, [float(r["train_abs_z_max"]) for r in hist_t],
                                           rtol=1e-6, atol=1e-6)
            for j in range(x.shape[1]):
                norms.append(dict(task=t, kind=name, channel=j, minimum=x[:, j].min(),
                                  maximum=x[:, j].max(), mean=mean[j], scale=scale[j], peak_z=peak[j]))
        err = np.concatenate([abs(q[1:, :7].astype(float)-u[:-1, :7]) for _, _, q, u in raw])
        check(err.max() == ref["max_label_vs_next_state_rad"], t)
        arm_mae = err.mean(1)*1000
        summary.append(dict(task=t, episodes=len(raw), windows=len(c), arm_post_p99_mrad=np.percentile(arm_mae, 99),
                            arm_post_max_mrad=arm_mae.max(), grip_min=y[:, 7].min(), grip_max=y[:, 7].max()))
        print(summary[-1], flush=True)
    return norms, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    norms, summary = verify(args.root)
    write(args.out/"ranges.csv", norms)
    write(args.out/"training.csv", summary)
