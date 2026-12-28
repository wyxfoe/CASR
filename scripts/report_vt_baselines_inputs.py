"""Optional CPU audit of prepared data against authorized source payloads before cache removal."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_vt_baselines_common import TASKS, record, require, sha, split, verify, write_csv
from scripts.report_vt_baselines_fr3 import INDEX, valid_times
from scripts.report_vt_baselines_uni import development


def uni_inputs(runs, batch):
    """Inspect every cached image, including both marker images, at the decision it belongs to."""
    import cv2
    import h5py

    cv2.setNumThreads(1)
    source, cache = runs / "univtac_20261223", batch / "uni/cache"
    spec, sequences = development(source)
    verify(cache, record(cache / "manifest.json")["files"])
    images = np.load(cache / "images.npy", mmap_mode="r", allow_pickle=False)
    require(images.shape == (580, 4, 256, 256, 3) and images.dtype == np.uint8, "Invalid Uni image cache")
    pixels = ["observation/head/rgb", "observation/wrist/rgb", "tactile/left_tactile/rgb_marker",
              "tactile/right_tactile/rgb_marker"]
    with np.load(cache / "frames.npz", allow_pickle=False) as z:
        bank = dict(z)
    rows, train_x, train_y = [], [], []
    pos = 0
    for name, scene, values, ticks in sequences:
        n = len(values)-16
        t = np.arange(n)
        ix = slice(pos, pos+n)
        np.testing.assert_array_equal(bank["ids"][ix], np.column_stack([np.full(n, scene), t]))
        np.testing.assert_array_equal(bank["state"][ix], values[:n])
        np.testing.assert_array_equal(bank["physical"][ix], ticks[:n])
        np.testing.assert_array_equal(bank["prev"][ix], pos+np.maximum(0, t-1))
        np.testing.assert_array_equal(bank["target"][ix], values[t[:, None]+np.arange(1, 17)])
        if name in spec["train"]:
            train_x.append(values[:-1])
            train_y.append(values[1:])
        with h5py.File(source / "data" / spec["files"][name]["file"], "r") as f:
            np.testing.assert_array_equal(bank["raw"][ix], f["embodiment/joint"][:n, :8].astype("f"))
            for k, column in enumerate(pixels):
                stream = f[column]
                require(len(stream) == len(values), "Sensor/state time mismatch")
                for i in t:
                    # The official stream encoder passed RGB directly to imencode.
                    raw = cv2.imdecode(np.frombuffer(stream[i], np.uint8), cv2.IMREAD_COLOR)
                    require(raw.shape == ((270, 480, 3) if k < 2 else (240, 320, 3)), column)
                    resized = cv2.resize(raw, (256, 256), interpolation=cv2.INTER_AREA)
                    np.testing.assert_array_equal(images[pos+i, k], resized)
        rows.append(dict(episode=name, split="train" if name in spec["train"] else "val",
                         windows=n, images=4*n, left_std=images[ix, 2].std(), right_std=images[ix, 3].std()))
        pos += n
    np.testing.assert_array_equal(bank["xtrain"], np.concatenate(train_x))
    np.testing.assert_array_equal(bank["ytrain"], np.concatenate(train_y))
    require(pos == 580 and len(bank["xtrain"]) == len(bank["ytrain"]) == 755, "Wrong Uni moments")
    return rows


def selected_frames(archive, stream, times):
    """Stream selected rows of a compressed .npy from a train/val cache, never whole episodes."""
    with ZipFile(archive) as z, z.open(stream+".npy") as f:
        version = np.lib.format.read_magic(f)
        reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, fortran, dtype = reader[version](f)
        require(dtype == np.uint8 and not fortran and min(times) >= 0 and max(times) < shape[0], archive)
        start = f.tell()
        size = int(np.prod(shape[1:]))
        out = {}
        for t in sorted(set(times)):
            f.seek(start + size*t)
            out[t] = np.frombuffer(f.read(size), dtype).reshape(shape[1:])
    return out


def fr3_inputs(runs, data, batch):
    """Every numeric window plus both observation times of one train and one val episode per task."""
    import cv2
    import pyarrow.parquet as pq

    cv2.setNumThreads(1)
    path = runs / "fr3_subtasks_20261217/index.json"
    require(sha(path) == INDEX, "Expected dit02 split")
    idx = record(path)
    folds = split([f"ep{i:03d}" for i in range(218)])
    require(folds == idx["split"], "Forbidden FR3 cohort")
    cache = batch / "fr3/cache"
    arrays, rows = {}, []
    for task in TASKS:
        p = cache / task
        hashes = record(p / "manifest.json")["sha256"]
        require(sha(p / "windows.npz") == hashes["windows.npz"], task)
        with np.load(p / "windows.npz", allow_pickle=False) as z:
            a = arrays[task] = dict(z)
        for k in ("rgb", "tactile"):
            a[k] = np.load(p / (k+".npy"), mmap_mode="r", allow_pickle=False)
        require(a["rgb"].shape == (len(a["ids"]), 2, 2, 256, 256, 3) and
                a["tactile"].shape == a["rgb"].shape[:-1] and
                a["rgb"].dtype == a["tactile"].dtype == np.uint8, task)
    pos = dict.fromkeys(TASKS, 0)
    for fold in ("train", "val"):
        witness = next(ep for ep in folds[fold] if len(idx["records"][ep]["bounds"]) == 5)
        for name in folds[fold]:
            ep = int(name[2:])
            group, index = ("lt", ep) if ep < 20 else ("long", ep-20)
            p = data / f"{group}_lerobot_v21/data/chunk-000/episode_{index:06d}.parquet"
            tab = pq.ParquetFile(p).read(columns=["observation.state", "action"], use_threads=False)
            state, action = (col.combine_chunks().values.to_numpy().reshape(-1, 8).astype("f")
                             for col in tab.columns)
            b = idx["records"][name]["bounds"]
            views = {}
            for task, lo, hi in zip(TASKS, b, b[1:]):
                t = valid_times(lo, hi)
                require(len(t) and t[0]-1 >= lo and t[-1]+16 < hi, "Cross-segment input or label")
                sl = slice(pos[task], pos[task]+len(t))
                a = arrays[task]
                np.testing.assert_array_equal(a["ids"][sl], np.column_stack([np.full(len(t), ep), t]))
                np.testing.assert_array_equal(a["state"][sl], state[t[:, None]+[-1, 0]])
                np.testing.assert_array_equal(a["target"][sl], action[t[:, None]+np.arange(1, 17)])
                if name == witness:
                    for j in range(2):
                        views[int(t[0])+j-1] = (task, pos[task], j)
                rows.append(dict(episode=name, split=fold, task=task, windows=len(t), first=t[0], last=t[-1],
                                 image_times=2 if name == witness else 0))
                pos[task] += len(t)
            if views:
                archive = data / "tac-loop/work/d1/cache_all" / (name+".npz")
                for key, stream in (("rgb", "cams"), ("tactile", "tactile")):
                    selected = selected_frames(archive, stream, views)
                    for t, (task, i, j) in views.items():
                        src = selected[t]
                        if key == "tactile":
                            src = np.stack([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA) for x in src])
                        np.testing.assert_array_equal(arrays[task][key][i, j], src)
        for task in TASKS:
            require(pos[task] == sum(idx["totals"][s][task]["windows"] for s in
                                     (("train",) if fold == "train" else ("train", "val"))), task)
    require(all(len(arrays[k]["ids"]) == pos[k] for k in TASKS), "Unaccounted FR3 windows")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--platform", choices=("uni", "fr3"), required=True)
    args = p.parse_args()
    rows = (uni_inputs(args.runs, args.batch) if args.platform == "uni"
            else fr3_inputs(args.runs, args.runs.resolve().parents[1], args.batch))
    write_csv(args.out, rows)
    print(args.platform, "numeric windows", sum(r["windows"] for r in rows),
          "images", sum(r["images"] if args.platform == "uni" else 4*r["image_times"] for r in rows))


if __name__ == "__main__":
    main()
