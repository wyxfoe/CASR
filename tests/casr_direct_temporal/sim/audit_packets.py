"""Read-only preflight of both Direct packet codecs against real archived request bytes.

Historical NF modes only supply recorded sensor inputs. Nothing is relabelled
or passed to any model. No network, solver, task reset or action submission.
"""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from adaptive_client import decode_packet, encode_packet
from adaptive_tac_archive import official
from casr_direct_temporal.sim import consumer, contract
from recog07_freeze_rollout_io import encoded, observation, raw_arrays, sha_array
from tacmind_rollout import checksum, preprocess, require


def one(root, original, direct):
    folder = root/"rollout"/"recog07"/f"{original}_s0"/"9000"
    read = contract.read
    receipt = read(folder/"completed.json")
    require(receipt["mode"] == original and receipt["seed"] == 0 and receipt["scene"] == 9000
            and receipt["official_valid"] and receipt["archive_complete"], "wrong sensor source")
    for name in ("results.json", "requests.json", "trajectory.npz", "frames.json"):
        require(checksum(folder/name) == receipt["sha256"][name], "changed recording")
    n = official(read(folder/"results.json"), receipt)["steps"]
    requests = read(folder/"requests.json")
    require([r["t"] for r in requests] == list(range(0, n, 4)), "missing request")
    raw = raw_arrays(folder, n+1)
    frames = read(folder/"frames.json")
    require(len(frames) == n+1, "frame count")
    with np.load(folder/"trajectory.npz", allow_pickle=False) as z:
        state = z["joints"]
    rows = deque(maxlen=32)
    tx, rx = set(), {}
    key = dict(mode=direct, visual_sampling=contract.SAMPLING[direct])
    for t in range(n+1):
        pixels = {k: v[t].copy() for k, v in raw.items()}
        require(frames[t]["t"] == t and frames[t]["sha256"] == {k: sha_array(v) for k, v in pixels.items()},
                "frame digest mismatch")
        if t == n:
            break
        rows.append(preprocess(observation(state[t], pixels)))
        if t % 4:
            continue
        r = requests[t//4]
        meta = contract.indices(t, direct)
        require(all(r[k] == v for k, v in meta.items() if k != "valid" or k in r)
                and meta["valid"] is (r["length"] > 0), "clock mismatch")
        packed = consumer.pack(list(rows), t, key)
        require({k: sha_array(v) for k, v in packed.items()} == r["input_sha256"], "packed input mismatch")
        if direct == "D_CUR":
            packed["rgb"] = packed["rgb"][-1:]
        require({k: sha_array(v) for k, v in packed.items()} == r["wire_sha256"], "wire input mismatch")
        headers, payload, tx = encode_packet(packed, direct, tx)
        require(len(headers["frames"]) == len(meta["wire_rgb_indices"]), "wire frame count")
        decoded, rx = decode_packet(headers, payload, direct, rx)
        require({k: sha_array(v) for k, v in decoded.items()} == r["input_sha256"], "decode mismatch")
    return dict(sensor_fixture=original, codec=direct, scene=9000, seed=0, requests=len(requests),
                frames_per_stream=n+1, all_hashes_equal=True, receipt_sha256=checksum(folder/"completed.json"),
                request_sha256=receipt["sha256"]["requests.json"])


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--st", type=Path, required=True)
    p.add_argument("--current", type=Path, required=True)
    args = p.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    contract.active()
    cv2.setNumThreads(1)
    results = [one(args.st.resolve(), "NF_SHORT", "D_SHORT"), one(args.current.resolve(), "NF_CUR", "D_CUR")]
    print(encoded(dict(checked=results, model_calls=0, rollouts=0)).decode().strip())


if __name__ == "__main__":
    main()
