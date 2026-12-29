"""Materialize the immutable Recog 07 train/validation pixel bank once, on CPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from recog07_freeze_train_data import (LEGACY, SPLIT, VERIFIED, atomic, catalog,
                                       publish, recording, sha)
from tacloop.datasets.tacmind import _h264_rows
from vt_baselines.common import digest, read

from .protocol import (EDGE, H, NATIVE_TASK, NTRAIN, NVAL, PROBE, RAW, SENSORS,
                       TICKS, check, indices, resize)

VAL_SHA = "03e0a03b064fd363ca345e69434630e7e2b379e0e777039dd600afe282f11e99"
RECIPE = {
    "format": "recog07-dp-vt-r1", "task": NATIVE_TASK, "split_sha256": SPLIT,
    "verified_sha256": VERIFIED, "legacy_manifest_sha256": LEGACY,
    "reference_val_sha256": VAL_SHA, "sensors": list(SENSORS),
    "raw_shapes": [list(s) for s in RAW], "edge": EDGE, "color": "rgb24",
    "resize": "cv2.INTER_AREA", "ntrain": NTRAIN, "nval": NVAL,
    "history": [-1, 0], "label_offsets": list(range(-1, H-1)),
    "state": "joint_pos[9]", "action": "7 affine absolute joint targets in rad, raw gripper",
    "training_frames": 22133, "control_hz": 20, "physics_hz": 100,
}


def source_plan(root):
    """catalog and recording resolve single-file paths only after the split check."""
    import av
    import cv2
    verified, rows = catalog(root)
    legacy = root / "cache_v1" / NATIVE_TASK / "complete.json"
    check(sha(legacy) == LEGACY, "unrecognized native window manifest")
    metadata = read(legacy)
    check(metadata["names"] == [r["name"] for r in rows] and metadata["horizon"] == H
          and metadata["catalog"] == VERIFIED and metadata["split_sha256"] == SPLIT
          and metadata["ntrain"] == 80 and metadata["action_offset"] == 0
          and verified["max_steps"] == 552 and rows[80]["seed"] == PROBE, "reference mismatch")
    return dict(recipe=RECIPE, rows=rows, spec=verified["spec"],
                source={f: sha(Path(__file__).with_name(f)) for f in ("prepare.py", "protocol.py")},
                versions=dict(av=av.__version__, cv2=cv2.__version__, numpy=np.__version__))


def stats(x, y):
    """Same population moments over all original training frames as native Recog DP."""
    def moments(a, dim):
        check(a.shape == (22133, dim) and a.dtype == np.float32 and np.isfinite(a).all(),
              "bad training support")
        a = a.astype("d")
        return dict(mean=a.mean(0).astype("f").tolist(),
                    std=np.maximum(a.std(0), 1e-6).astype("f").tolist())
    return {"observation.state": moments(x, 9), "action": moments(y, 8)}


def raw_probe(root, row):
    """Retain the first five validation frames for independent worker packing at 0 and 4."""
    check(row["seed"] == PROBE and row["split"] == "val", "wrong probe recording")
    rows = slice(0, max(TICKS) + 1)
    with recording(root, row) as ep:
        return dict(state=ep.proprio(rows), **{k: _h264_rows(ep.demo["obs"][k], rows) for k in SENSORS})


def decode(root, row):
    n, count = row["frames"], row["count"]
    images = np.empty((count, 4, EDGE, EDGE, 3), dtype=np.uint8)
    with recording(root, row) as ep:
        x, y = ep.proprio(slice(0, n)), ep.action(slice(0, n))
        check(x.shape == (n, 9) and y.shape == (n, 8)
              and np.isfinite(x).all() and np.isfinite(y).all(), "invalid numeric data")
        for i, key in enumerate(SENSORS):
            images[:, i] = resize(key, _h264_rows(ep.demo["obs"][key], slice(0, count)))
    return dict(state=x, actions=y, images=images)


def shard(cache, row):
    return cache / str(row["seed"]) / "data.npz"


def build_row(root, cache, row):
    """A directory rename publishes data and its checksum together, including on resume."""
    path = shard(cache, row)
    if not path.parent.exists():
        with tempfile.TemporaryDirectory(dir=cache, prefix=".decode-") as tmp:
            data = decode(root, row)
            name = Path(tmp) / path.name
            with atomic(name) as fp:
                np.savez(fp, **data)
            publish(name.with_suffix(".json"), dict(row=row, sha256=sha(name)))
            os.rename(tmp, path.parent)
    stamp = read(path.with_suffix(".json"))
    check(stamp["row"] == row and sha(path) == stamp["sha256"], "damaged cache row " + row["name"])
    with np.load(path, allow_pickle=False) as z:
        return stamp["sha256"], z["state"], z["actions"]


def reduce_rows(root, rows, results):
    train_x, train_y, ids, target, hashes = [], [], [], [], {}
    for row, (checksum, x, y) in zip(rows, results, strict=True):
        hashes[str(row["seed"])] = checksum
        if row["split"] == "train":
            train_x.append(x)
            train_y.append(y)
        else:
            t, _, future = indices(len(x))
            ids.extend((row["seed"], int(i)) for i in t)
            target.append(y[future])
        if len(hashes) == 1 or len(hashes) % 10 == 0:
            print("checked", len(hashes), "of", len(rows), flush=True)
    reference = root / "policy" / "caps01" / NATIVE_TASK / "vision_s0" / "val.npz"
    check(sha(reference) == VAL_SHA, "unexpected native validation labels")
    with np.load(reference, allow_pickle=False) as old:
        np.testing.assert_array_equal(ids, old["ids"])
        np.testing.assert_array_equal(np.concatenate(target), old["target"])
    return hashes, stats(np.concatenate(train_x), np.concatenate(train_y))


def prepare(root, cache, workers=2):
    import cv2
    cv2.setNumThreads(1)
    plan = source_plan(root)
    rows = plan["rows"]
    if cache.exists():
        check(read(cache / "plan.json") == plan, "different cache contract")
    else:
        cache.mkdir(parents=True)
        publish(cache / "plan.json", plan)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = pool.map(lambda r: build_row(root, cache, r), rows)
        hashes, moments = reduce_rows(root, rows, records)
    probe = cache / "probe.npz"
    raw = raw_probe(root, rows[80])
    if not probe.exists():
        with atomic(probe) as fp:
            np.savez(fp, **raw)
    with np.load(probe, allow_pickle=False) as ref:
        for key, val in raw.items():
            np.testing.assert_array_equal(val, ref[key])
    receipt = dict(plan_sha256=sha(cache / "plan.json"), episodes=hashes,
                   probe_sha256=sha(probe), stats=moments, stats_sha256=digest(moments))
    stamp = cache / "complete.json"
    if stamp.exists():
        check(read(stamp) == receipt, "cache receipt mismatch")
    else:
        publish(stamp, receipt)
    print(json.dumps(dict(cache_sha256=sha(stamp), stats_sha256=digest(moments),
                          episodes=len(rows), train=NTRAIN, val=NVAL)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="bench with hdf5, cache_v1 and policy")
    parser.add_argument("--cache", type=Path, required=True, help="new shared Recog 07 cache directory")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    prepare(args.root, args.cache, args.workers)
