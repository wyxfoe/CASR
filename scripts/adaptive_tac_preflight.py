"""Read-only CPU reference for Recog 07 validation 1201007 at t=0,4,52.

No socket, policy, Kit, or reset. Compare the cache replay to the live
preprocessor and the physical t..t+15 labels to training predictions. An
optional worker NPZ carries ids [3,2], target and noise [3,16,8] at draw 0.
The controller owns generation of those worker responses.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from adaptive_tac_archive import indices
from recog07_freeze_report_trace import noise_hash
from recog07_freeze_rollout_io import (TICKS, VAL, encoded, observation, pixel_row, publish,
                                      sha_array, validation_rows)
from tacmind_rollout import checksum, preprocess, require


def reference(root, pack=None):
    state, labels, images = validation_rows(root)
    rows = [preprocess(observation(q, pixel_row(images, t))) for t, q in enumerate(state)]
    packets = []
    for t in TICKS:
        idx = indices(t, "Full")
        packet = dict(state=rows[t][0], rgb=np.stack([rows[i][1] for i in idx["rgb_indices"]]),
                      touch=np.stack([rows[i][2] for i in idx["touch_indices"]]),
                      length=np.int64(idx["length"]))
        if pack is not None:
            check_arrays(pack(rows[max(0, t-31):t+1]), packet)
        packets.append(packet)
    batched = {k: np.stack([packet[k] for packet in packets]) for k in packets[0]}
    batched["ids"] = np.array([(VAL, t) for t in TICKS], dtype=np.int64)
    return batched, np.stack([labels[t:t+16] for t in TICKS])


def check_arrays(actual, expected):
    for k, x in expected.items():
        a = np.asarray(actual[k])
        require(a.shape == x.shape and a.dtype == x.dtype and np.array_equal(a, x), "mismatched "+k)


def predictions(path, ids, labels):
    with np.load(path, allow_pickle=False) as arrays:
        keys, target, pred = arrays["ids"], arrays["target"], arrays["pred"]
    require(keys.ndim == 2 and keys.shape[1] == 2 and keys.dtype == np.int64
            and len(np.unique(keys, axis=0)) == len(keys), "invalid validation identities")
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    slots = [lookup[tuple(k)] for k in ids]
    require(target.shape == (len(keys), 16, 8) and pred.shape == (4, *target.shape)
            and pred.dtype == np.float32 and np.isfinite(pred[0, slots]).all(), "prediction schema")
    check_arrays({"target": target[slots]}, {"target": labels})
    return pred[0, slots]


def deployment(path, ids, baseline):
    with np.load(path, allow_pickle=False) as arrays:
        check_arrays(arrays, {"ids": ids})
        action, noise = arrays["target"], arrays["noise"]
    require(action.shape == noise.shape == baseline.shape and action.dtype == noise.dtype == np.float32
            and np.isfinite(action).all(), "worker array schema")
    for k, sample in zip(ids, noise):
        require(sha_array(sample) == noise_hash(int(k[0]), int(k[1])), "different FM noise")
    error = abs(action.astype(float) - baseline.astype(float))
    arm = error[:, :, :7].max(axis=(1, 2))
    gripper = error[:, :, 7].max(axis=1)
    return dict(arm_max_mrad=(1000*arm).tolist(), gripper_max=gripper.tolist(),
                passed=bool((arm <= .005).all() and (gripper <= .05).all()))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--check-packer", action="store_true")
    p.add_argument("--replay", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--worker-plans", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.worker_plans and not (args.predictions and args.replay):
        p.error("--worker-plans needs both --replay and --predictions")
    root = args.root.resolve(strict=True)
    os.environ.setdefault("HDF5_PLUGIN_PATH", str(root / "deps/hdf5plugin/plugins"))
    cv2.setNumThreads(1)
    pack = None
    if args.check_packer:
        from adaptive_sensors import pack_history
        pack = pack_history
    packets, labels = reference(root, pack)
    report = dict(validation=VAL, ticks=TICKS, resets=0, checked_live_packer=pack is not None,
                  inputs={k: sha_array(v) for k, v in packets.items()}, labels_sha256=sha_array(labels),
                  noise_sha256=[noise_hash(VAL, t) for t in TICKS], deployment=None)
    if args.replay:
        with np.load(args.replay, allow_pickle=False) as data:
            check_arrays(data, packets)
        report["replay_sha256"] = checksum(args.replay)
    if args.predictions:
        pred = predictions(args.predictions, packets["ids"], labels)
        report["predictions_sha256"] = checksum(args.predictions)
        if args.worker_plans:
            report["deployment"] = deployment(args.worker_plans, packets["ids"], pred)
            report["worker_plans_sha256"] = checksum(args.worker_plans)
    if args.out:
        publish(args.out, report)
    print(encoded(report).decode().strip())
    if args.worker_plans:
        require(report["deployment"]["passed"], "physical action preflight exceeds native tolerance")


if __name__ == "__main__":
    main()
