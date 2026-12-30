"""Read-only CPU provenance checks against the sealed Direct and Short records.

Use the historical adaptive and spatiotemporal run roots, with scripts and the
original flow backbone on PYTHONPATH. This intentionally needs neither a vision
encoder nor held-out data. The controller separately checks every remote shard.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from adaptive_client import decode_packet, encode_packet
from adaptive_plan import digest, emit, encoded, read, require, sha
from adaptive_policy import make_policy, tensor_hashes
from adaptive_sensors import load_sensor, tactile_tokens, window_indices
from scripts.casr_st.protocol import CACHE, verify_short
from scripts.casr_st.spec import DIRECT_TEMPORAL, PARAMETERS, PARENT, SAMPLING, TASK
from scripts.casr_direct_temporal.model import check_modes


def array_sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def verify_initial_states(adaptive, st):
    parents = read(st / "control/parents.json")
    records = []
    for seed in range(3):
        old = parents[f"D_s{seed}"]
        reference = None
        for run, variant in ((adaptive, "D"), (st, "D_SPAVG")):
            path = run / "train" / TASK / f"{variant}_s{seed}"
            meta = read(path / "manifest.json")
            done = read(path / "completed.json")
            require((meta["task"], meta["mode"], meta["seed"]) == (TASK, variant, seed)
                    and meta.get("parent_mode", variant) == "D"
                    and meta["params"] == PARAMETERS["D"] and done["optimizer_steps"] == 8000
                    and done["sha256"]["manifest.json"] == sha(path / "manifest.json")
                    and done["streams"] == old["streams"]
                    and meta["stats_sha256"] == old["stats_sha256"]
                    and meta["init_tensors"] == old["init_tensors"]
                    and meta["init_sha256"] == digest(old["init_tensors"]),
                    "unmatched reference or initialization")
            if variant == "D":
                reference = sha(path / "manifest.json")
                require(old["manifest_sha256"] == reference, "changed parent manifest")
            else:
                spatial = sha(path / "manifest.json")
        for mode in ("D", *PARENT):
            model = make_policy(mode, TASK, seed, "cpu")
            hashes = tensor_hashes(model.state_dict())
            dims = {name: list(p.shape) for name, p in model.named_parameters()}
            if mode == "D":
                shapes = dims
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            require(hashes == old["init_tensors"] and dims == shapes
                    and n == PARAMETERS["D"], "mismatched named initial state")
            records.append(dict(seed=seed, mode=mode, params=n, tensors=len(dims),
                                shapes_sha256=digest(dims), init_sha256=digest(hashes),
                                direct_manifest_sha256=reference, spatial_manifest_sha256=spatial))
            del model
    return records


def verify_cache_records(long, short):
    parent = read(long / "complete.json")
    stats = parent["metadata"]
    require(sha(long / "complete.json") == CACHE and stats["action_offset"] == 0
            and stats["state_dim"] == 9 and stats["horizon"] == 16 and stats["hz"] == 20,
            "different Recog supervision")
    short_sha = verify_short(short, parent)
    plan = read(short / "plan.json")
    counts = dict(train=0, val=0)
    windows = dict(train=0, val=0)
    for i, row in enumerate(plan["rows"]):
        original = read(long / "evidence" / f"part{i:03d}.json")
        receipt = read(short / "evidence" / f"part{i:03d}.json")
        require(set(receipt["common"]) == {"ids", "state", "target", "current", "touch",
                                           "instant", "length"}
                and original["sha256"] == receipt["long_sha256"]
                and all(row[k] == original[k] for k in ("episode", "ids", "n", "ordinal", "pads",
                                                         "rgb", "source_sha256", "split", "state",
                                                         "target", "touch_indices")),
                "mismatched paired evidence")
        ticks = np.arange(row["n"], dtype=np.int64)
        vi, ti, length = window_indices(ticks, visual_sampling="short")
        plain, _, _ = window_indices(ticks)
        require(array_sha(vi) == row["rgb_indices"]
                and array_sha(plain) == row["long_rgb_indices"] == original["rgb_indices"]
                and array_sha(ti) == row["touch_indices"]
                and array_sha(length) == row["length"], "different camera/pad clocks")
        counts[row["split"]] += 1
        windows[row["split"]] += len(ticks)
    require(counts == dict(train=80, val=10) and windows == dict(train=20933, val=2318),
            "wrong split")
    require(sha(short / "sensor.pt") == parent["sensor_sha256"], "changed AE bundle")
    enc, rest, scale = load_sensor(short / "sensor.pt", "cpu")
    require(array_sha(rest.numpy()) == stats["calibration"]["rest_sha256"]
            and scale == stats["calibration"]["scale"], "changed AE calibration")
    with np.load(short / "replay.npz", allow_pickle=False) as data:
        require(data["ids"].tolist() == [[1201007, i] for i in (0, 4, 52)],
                "incorrect replay sample")
        samples = {k: data[k] for k in ("state", "rgb", "length", "touch")}
    # The only RGB from the short probe used for D_CUR is the current pair.
    wires = {}
    for mode in PARENT:
        prev = {}
        received = []
        width = 1 if SAMPLING[mode] == "current" else 17
        for i in range(len(samples["state"])):
            packet = {k: a[i] for k, a in samples.items()}
            if width == 1:
                packet["rgb"] = np.repeat(packet["rgb"][-1:], 17, axis=0)
            meta, arrays, _ = encode_packet(packet, mode, set(prev))
            decoded, prev = decode_packet(meta, arrays, mode, prev)
            require(len(meta["frames"]) == width
                    and all(np.array_equal(decoded[k], a) for k, a in packet.items()),
                    "replay packet mismatch")
            received.append(decoded["touch"])
        t, e = tactile_tokens(enc, rest, scale, torch.from_numpy(np.stack(received)))
        sig = tensor_hashes({"touch": t, "instant": e})
        require(all(sig[k] == stats["cpu_reference"][k] for k in sig),
                "different original CPU replay touch")
        wires[mode] = dict(wire_frames=width, **sig)
    return dict(banks=dict(current=CACHE, short=short_sha), episodes=counts, windows=windows,
                sensor_sha256=parent["sensor_sha256"], calibration=stats["calibration"],
                reference_packets=wires)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adaptive", type=Path)
    parser.add_argument("st", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    require(DIRECT_TEMPORAL and PARENT == {"D_SHORT": "D", "D_CUR": "D"}, "wrong batch")
    report = dict(
        cache=verify_cache_records(args.adaptive / "cache" / TASK, args.st / "short/cache" / TASK),
        named_initialization=verify_initial_states(args.adaptive, args.st),
        cpu_fixtures={mode: check_modes(None, mode)["modes"][mode] for mode in PARENT},
    )
    emit(args.out, encoded(report))
    print(f"Verified Direct initialization and frozen sensor records. SHA-256 {sha(args.out)}")


if __name__ == "__main__":
    main()
