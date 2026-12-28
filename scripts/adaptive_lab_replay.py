"""CPU-only alignment check on the pinned first clean51 validation demonstration.

Use --shared with the integrated adaptive_sensors module and --replay with the
cache builder's replay.npz. No policy, simulator or model weights are loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_lab_archive import PACKED, checked_packet, fingerprint, indices, s3_state
from tacmind_rollout import checksum, read, require
from univtac_data import EXEC, H, TASK, episode
from univtac_vt_data import SPLIT, fingerprint as manifest_hash

VALIDATION = (0, 8, 16)


def compare(root, replay=None, pack_history=None):
    split = read(root / "data/isaac51" / TASK / "verified_16.json")
    require(manifest_hash(split) == SPLIT and split["val"][0] == "episode_083",
            "clean51 development split changed")
    row = split["files"]["episode_083"]
    q, rgb, touch = episode(root, row)
    state = np.stack([s3_state(x) for x in q])
    n = len(q) - H
    # Read only two numeric arrays from the original archive. No old visual features.
    old = root / "unidev01/cache" / TASK / "episode_083.npz"
    require(checksum(old) == "cf80c206a2b390a610c9af0c877b39852377c29cdbe55a82dc1695f722b808d2",
            "changed S3 reference")
    with np.load(old, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["cond"][:, :8], state[:n])
        target = q[np.arange(n)[:, None] + np.arange(1, H+1)].copy()
        target[..., 7] /= .04
        np.testing.assert_array_equal(reference["target"], target)
    packets, windows = {}, []
    for t in range(0, n, EXEC):
        ri, ti = indices(t)
        expected = dict(state=state[t], rgb=rgb[ri], touch=touch[ti], length=np.int64(min(t, 31)))
        if pack_history is not None:
            history = list(zip(state[max(0, t-31):t+1], rgb[max(0, t-31):t+1],
                               touch[max(0, t-31):t+1], strict=True))
            packed, _ = checked_packet(history, t, pack_history)
            for k in PACKED:
                np.testing.assert_array_equal(packed[k], expected[k])
        if t in VALIDATION:
            packets[t] = expected
        windows.append(dict(t=t, length=int(expected["length"]), rgb_idx=ri.tolist(), touch_idx=ti.tolist(),
                            input_sha256=dict(zip(PACKED, fingerprint(expected).astype(str).tolist()))))
    if replay:
        with np.load(replay, allow_pickle=False) as recorded:
            require(set(recorded.files) >= {*PACKED, "ids"}, "incomplete raw replay")
            np.testing.assert_array_equal(recorded["ids"], [[row["seed"], t] for t in VALIDATION])
            for name in PACKED:
                reference = np.stack([packets[t][name] for t in VALIDATION])
                require(recorded[name].dtype == reference.dtype, "bad replay dtype " + name)
                np.testing.assert_array_equal(recorded[name], reference)
    return dict(episode="episode_083", source_sha256=row["sha256"], states=len(q), label_windows=n,
                shared_pack_checked=pack_history is not None, replay_sha256=checksum(replay) if replay else None,
                decisions=windows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="parent of data/ and unidev01/")
    p.add_argument("--replay", type=Path)
    p.add_argument("--shared", action="store_true")
    args = p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    pack_history = None
    if args.shared:
        from adaptive_sensors import pack_history
    print(json.dumps(compare(args.data, args.replay, pack_history), indent=2))


if __name__ == "__main__":
    main()
