"""Reproduce the 20 Hz Recog 07 command envelope from training actions only.

Run on CPU. The pinned catalog and split are checked before opening any HDF5
file. No data loaders, models, validation episodes or test payloads are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tacloop.splits import split_names

TASK = "recog/07"
VERIFIED = "9c6679880b526836c9dc664ad2cea9d24dad810b8bfe0ce7bc02c92dbe0a6387"
COLLECTION = "9c8fc4cf626229d9b66a2ebf982dcca15ee0f9629fc70c960176fc86689d44d8"
SPLIT = "384229da40904e6cd08b8b94a522a74c64c9c613fd8f99d36467085d8b7483ae"
AXIS_MRAD = (37, 70, 38, 62, 16, 25, 52)
NORM_MRAD = 94


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(folder):
    def pinned(filename, checksum):
        path = folder / filename
        check(path.resolve() == path, f"unexpected link {path}")
        data = path.read_bytes()
        check(digest(data) == checksum, f"unexpected {filename}")
        return json.loads(data)

    v = pinned("verified.json", VERIFIED)
    c = pinned("collection.json", COLLECTION)
    rows = {f'{TASK}/{r["seed"]}': r for r in c["episodes"]}
    split = dict(zip(("train", "val", "test"), map(sorted, split_names(rows, seed=0))))
    check(len(rows) == len(c["episodes"]) == 100 and len(split["train"]) == 80
          and split == v["split"] and v["catalog_sha256"] == COLLECTION
          and digest(json.dumps(split, sort_keys=True).encode()) == SPLIT == v["split_sha256"]
          and v["task"] == TASK and v["action_offset"] == 0 and v["spec"]["fps"] == 20,
          "unverified split or control contract")
    return v["spec"], [rows[key] for key in split["train"]]


def train_commands(root, sources, *, include_initial=False):
    os.environ.setdefault("HDF5_PLUGIN_PATH", str(root / "deps/hdf5plugin/plugins"))
    import h5py

    folder = root.resolve() / "hdf5" / TASK
    spec, rows = manifest(folder)
    for row in rows:
        name = f'episodes/recog7_seed{row["seed"]}.hdf5'
        path = folder / name
        check(row["file"] == name and path.resolve() == path and path.stat().st_size == row["bytes"],
              f"unexpected source {name}")
        with h5py.File(path, "r") as f:
            demo = f["data/demo_0"]
            meta = json.loads(f["data"].attrs["env_args"])
            joint = meta["joint_action"]
            check(meta["task_id"] == 7 and meta["suite"] == "tac_recog"
                  and meta["control_dt"] == .05 and meta["physics_dt"] == .01
                  and joint["observations"] == "pre-action"
                  and all(joint[k] == spec[k] for k in
                          ("arm_offset", "arm_scale", "arm_joint_names", "state_names"))
                  and demo.attrs["seed"] == row["seed"]
                  and demo.attrs["num_samples"] == row["frames"], f"metadata {name}")
            if include_initial:
                q0 = demo["obs/joint_pos"][0]
                check(q0.shape == (9,) and q0.dtype == np.float32 and np.isfinite(q0).all(),
                      f"invalid initial state {name}")
            a = demo["actions"][:]
            check(a.shape == (row["frames"], 8) and a.dtype == np.float32
                  and np.isfinite(a).all(), f"invalid actions {name}")
        # Reproduce the physical targets in the recorded precision before subtraction.
        u = a[:, :7] * np.float32(joint["arm_scale"]) + np.float32(joint["arm_offset"])
        lo, hi = np.asarray(joint["arm_position_limits"]).T
        check(((lo <= u) & (u <= hi)).all(), f"outside arm limits {name}")
        sources.append(dict(file=name, frames=len(a), catalog_sha256=row["sha256"],
                            actions_f32le_sha256=digest(a.astype("<f4").tobytes()),
                            targets_f32le_sha256=digest(u.astype("<f4").tobytes())))
        if include_initial:
            sources[-1]["q0_f32le_sha256"] = digest(q0.astype("<f4").tobytes())
            u = np.vstack([q0[:7], u])
        yield row["seed"], u


def derive(records):
    """Each pair belongs to a single episode. Never concatenate before differencing."""
    count = frames = 0
    peaks = np.zeros(8)
    locations = [None] * 8
    for seed, arm in records:
        x = np.asarray(arm, dtype=np.float64)
        check(x.ndim == 2 and x.shape[1] == 7 and len(x) >= 2 and np.isfinite(x).all(),
              "need complete 7-axis arm targets")
        diff = np.diff(x, axis=0) * 1000
        values = np.column_stack([abs(diff), np.linalg.norm(diff, axis=1)])
        rows = values.argmax(axis=0)
        for i, t in enumerate(rows):
            if locations[i] is None or values[t, i] > peaks[i]:
                peaks[i] = values[t, i]
                locations[i] = dict(seed=int(seed), t=int(t + 1))
        count += 1
        frames += len(x)
    check(count > 0, "empty split")
    return dict(episodes=count, rows=frames, adjacent_pairs=frames-count, dt_s=.05,
                axis_max_mrad=peaks[:-1].tolist(), l2_max_mrad=float(peaks[-1]),
                maxima_locations_axis_then_l2=locations,
                axis_limit_mrad=np.ceil(peaks[:-1]).astype(int).tolist(),
                l2_limit_mrad=int(np.ceil(peaks[-1])))


def movement(arm, fingers, joints):
    """Evaluate complete sent commands 0..T-1 against the post-action states 1..T."""
    u, g, q = [np.asarray(x, dtype=np.float64) for x in (arm, fingers, joints)]
    check(u.ndim == 2 and len(u) and u.shape[1] == 7 and g.shape == (len(u), 2)
          and q.shape == (len(u)+1, 9) and all(np.isfinite(x).all() for x in (u, g, q)),
          "incomplete or nonfinite movement arrays")
    delta = 1000 * np.diff(u, axis=0, prepend=q[:1, :7])
    size = np.linalg.norm(delta, axis=1)
    fail = (abs(delta) > AXIS_MRAD).any(axis=1) | (size > NORM_MRAD)
    err = (g - q[1:, 7:]) * 1000
    return dict(continuous=int(not fail.any()), discontinuities=int(fail.sum()),
                first_jump_t=int(np.argmax(fail)) if fail.any() else None,
                peak_joint_step_mrad=float(abs(delta).max()), peak_l2_step_mrad=float(size.max()),
                arm_mae_mrad=float(abs(u-q[1:, :7]).mean()*1000),
                finger_mae_mm=float(abs(err).mean()), opening_mae_mm=float(abs(err.sum(1)).mean()))


def reference(root):
    sources = []
    stats = derive(train_commands(root, sources))
    check(stats["episodes"] == 80 and stats["rows"] == 22133
          and stats["adjacent_pairs"] == 22053 and stats["axis_limit_mrad"] == list(AXIS_MRAD)
          and stats["l2_limit_mrad"] == NORM_MRAD, "train envelope changed")
    return dict(task=TASK, split="train", split_sha256=SPLIT, verified_sha256=VERIFIED,
                collection_sha256=COLLECTION, sources=sources, summary=stats,
                source_root="runs/bench_dev_20261221/hdf5/recog/07",
                dataset="data/demo_0/actions", script="scripts/recog07_freeze_report_scale.py",
                formula="float32(a[:, :7] * arm_scale + arm_offset), then float64. "
                        "Ceil axis and L2 maxima of 1000 * within-episode first differences.",
                hashes="catalog_sha256 is declared by collection. Both array digests recomputed "
                       "from little-endian C-order float32 data. No RGB streams read.")


def initial_check(records):
    """The supplied records are [q0_arm, u0, ..., u_last] for each training episode."""
    pairs, failures = [], []
    for seed, x in records:
        pair = np.asarray(x[:2], dtype=np.float64)
        check(pair.shape == (2, 7) and np.isfinite(pair).all(), "invalid initial pair")
        step = (pair[1] - pair[0]) * 1000
        if np.any(abs(step) > AXIS_MRAD) or np.linalg.norm(step) > NORM_MRAD:
            failures.append(seed)
        pairs.append((seed, pair))
    return dict(initial=derive(pairs), violations=failures, axis_limit_mrad=list(AXIS_MRAD),
                l2_limit_mrad=NORM_MRAD, comparison="1000 * (u[0] - joints[0, :7])",
                t_index="pair slot 1 is command 0")


def initial_reference(root):
    sources = []
    report = initial_check(train_commands(root, sources, include_initial=True))
    check(report["initial"]["episodes"] == 80, "incomplete initial reference")
    return dict(task=TASK, split="train", split_sha256=SPLIT, verified_sha256=VERIFIED,
                collection_sha256=COLLECTION, sources=sources, summary=report,
                dataset="data/demo_0/obs/joint_pos[0] and data/demo_0/actions[0]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="bench_dev_20261221")
    parser.add_argument("--initial-check", action="store_true",
                        help="separately compare command 0 to the measured initial pose")
    args = parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", 'set CUDA_VISIBLE_DEVICES=""')
    report = initial_reference(args.root) if args.initial_check else reference(args.root)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2,
                     allow_nan=False))


if __name__ == "__main__":
    main()
