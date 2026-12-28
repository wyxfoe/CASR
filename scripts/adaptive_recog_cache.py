"""Build isolated Recog 07 shards and seal the train/val bank on CPU.

Invoke build once per assigned shard. The cache argument is the parent of
recog07/. Each episode has one NPZ. Only reduce publishes complete.json.
audit and verify are read-only. No operation fits a model or opens test payloads.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

import adaptive_recog_cache_data as data
import adaptive_sensors as sensors
import recog07_freeze_train_data as native
from adaptive_recog_cache_data import TASK
from openvitac_fm import ROOT, digest, statistics
from recog07_freeze_train_data import (NTRAIN, NVAL, PROBE, TICKS, array_sha, atomic,
                                      publish, read, require, sha)


FORMAT = "adaptive-recog07-r1"
FEATURES = {"current": (64, 1024), "past": (64, 1024), "touch": (16, 512), "instant": (2, 64)}
# Recomputed from the independent timeline64 Recog numeric receipts, in native split order.
EXPECTED = {
    "train": {"ids": "17d350082ee0752ff7aee9830540393aa0a67fdfb6c1d114320fb58da9817c74",
              "target": "61aaa087b71ee3f207012c6ab11614a8d1a6a11bd0d190f7de10547ec597b970"},
    "val": {"ids": "e3bf7468ffa2e924964d8053e2d4ac37302e44f0f4614220ea1fbb2d85d89006",
            "target": "7b5d195fe701f472a356f8c82cc52642ec732a4e4be26864185f827ed87829f5"},
}
TRAIN_PADS = "c44ecaae4071984d9bc55cbc01c717208bda5aefd103ee2d6c4bf7e30b1e0bca"


def code_hashes():
    files = ("scripts/adaptive_sensors.py", "scripts/adaptive_recog_cache.py",
             "scripts/adaptive_recog_cache_data.py", "scripts/recog07_freeze_train_data.py",
             "scripts/recog07_freeze_common.py", "scripts/tacmind_features.py",
             "scripts/train_policy.py", "scripts/train_tactile_vqvae.py", "scripts/sim_touch_codes.py",
             "scripts/openvitac_fm.py", "scripts/tacmind_rollout.py", "tacloop/datasets/tacmind.py",
             "tacloop/splits.py", "tacloop/video_memory.py", "tacloop/looped_dit.py",
             "tacloop/tactile_tokenizer.py")
    return {k: sha(ROOT / k) for k in files}


def plan_for(root, tok, shards, batch, revision):
    require(1 <= shards <= 90 and 1 <= batch <= 128, "invalid shard count or batch")
    require(re.fullmatch("[0-9a-f]{40}", revision), "set CASR_GIT_REVISION to deployed SHA")
    table, rows, spec, sensor = data.sources(root, tok)
    plan = dict(format=FORMAT, task=TASK, revision=revision, code_sha256=code_hashes(),
                rows=rows, spec=table["spec"], verified=native.VERIFIED, legacy=native.LEGACY,
                collection=table["catalog_sha256"], split_sha256=native.SPLIT,
                ntrain=NTRAIN, nval=NVAL, shards=shards, batch=batch, hz=20, horizon=16,
                action_offset=0, state_dim=9, no_vq=True, cameras=list(native.CAMERAS),
                fingers=list(native.TACTILE), current_offsets=[0]*4, past_offsets=list(sensors.PAST_OFFSETS),
                touch_offsets=list(sensors.TOUCH_OFFSETS), pad="left repeat, empty past zero",
                video="independent BF16 V-JEPA 2, FP16 4x4 grid, camera/time/row/column",
                current="2 slots, FP32 mean before trainable projection in policy",
                past="FP32 mean over consecutive 4 slots per camera and cell, FP16 storage",
                tactile="FP32 continuous AE, finger then time, E before temporal convolution",
                ae=spec["ae"], jepa=spec["jepa"], calibration=spec["files"]["sensor.npz"],
                rest=array_sha(sensor["rest"].numpy()), scale=sensor["scale"])
    return plan, sensor


def share_json(path, value):
    try:
        publish(path, value)
    except FileExistsError:
        require(read(path) == value, "changed existing " + path.name)


def verify_sensor(path, sensor):
    actual = torch.load(path, map_location="cpu", weights_only=True)
    require(actual.keys() == sensor.keys() and actual["scale"] == sensor["scale"]
            and torch.equal(actual["rest"], sensor["rest"]), "changed sensor calibration")
    for k in ("enc", "vq"):
        require(actual[k].keys() == sensor[k].keys() and all(
            a.dtype == actual[k][key].dtype and torch.equal(a, actual[k][key])
            for key, a in sensor[k].items()), "changed AE weights")
    return sha(path)


def save_sensor(path, sensor):
    try:
        with atomic(path) as f:
            torch.save(sensor, f)
    except FileExistsError:
        pass  # All workers verify the published tensor values, including the first writer.
    return verify_sensor(path, sensor)


def save_arrays(path, arrays):
    try:
        with atomic(path) as f:
            np.savez(f, **arrays)
    except FileExistsError:
        # An interrupted job may have published arrays before its receipt.
        compare_arrays(path, arrays)
    return sha(path)


def compare_arrays(path, arrays):
    with np.load(path, allow_pickle=False) as stored:
        require(sorted(stored.files) == sorted(arrays), "incorrect archive fields")
        for k, a in arrays.items():
            x = stored[k]
            require(x.dtype == a.dtype and np.array_equal(x, a), "changed " + path.name + "/" + k)


def check_part(row, a):
    n = row["count"]
    schema = {k: (np.float16, dims) for k, dims in FEATURES.items()}
    schema.update(state=(np.float32, (9,)), target=(np.float32, (16, 8)),
                  ids=(np.int64, (2,)), length=(np.int64, ()))
    require(a.keys() == schema.keys(), "incorrect cache fields")
    for k, (dtype, dims) in schema.items():
        require(a[k].shape == (n, *dims) and a[k].dtype == dtype
                and np.isfinite(a[k]).all(), "invalid feature " + k)
    np.testing.assert_array_equal(a["ids"], data.ids(row))
    np.testing.assert_array_equal(a["length"], data.indices(n)[2])
    require(not a["past"][0].any(), "history present at segment start")
    require(np.array_equal(a["target"][:-1, 1:], a["target"][1:, :-1]), "command alignment")
    for k in FEATURES:
        content = a[k][..., :64] if k == "touch" else a[k]
        valid = content[1:] if k == "past" else content
        require(np.any(valid, axis=-1).all(), "empty token " + k)


def filenames(row):
    part = f"part{row['ordinal']:03d}"
    return part + ".npz", "evidence/" + part + ".json", "evidence/" + part + "_pads.npz"


def identity(plan, row):
    vi, ti, _ = data.indices(row["count"])
    return dict(plan_digest=digest(plan), ordinal=row["ordinal"], episode=row["seed"],
                split=row["split"], n=row["count"], source_sha256=row["sha256"],
                rgb_indices=array_sha(vi), touch_indices=array_sha(ti), ids=array_sha(data.ids(row)))


def extract(vm, net, rest, scale, rgb, pads, batch):
    device = rest.device
    video = torch.as_tensor(rgb, device=device)
    touch = torch.as_tensor(pads[:len(rgb)], device=device)
    arrays = {}
    for start in range(0, len(rgb), batch):
        stop = min(start + batch, len(rgb))
        result = sensors.encode_sequence(vm, net, rest, scale, video, touch, np.arange(start, stop))
        for k, x in result.items():
            value = x.cpu().numpy()
            if k not in arrays:
                arrays[k] = np.empty((len(rgb), *value.shape[1:]), dtype=value.dtype)
            arrays[k][start:stop] = value
    return arrays


def materialize(root, folder, plan, row, tok, vm, net, rest, scale):
    part, evidence, calibration = filenames(row)
    q, target, rgb, pads = data.read_episode(root, row, plan["spec"])
    arrays = extract(vm, net, rest, scale, rgb, pads, plan["batch"])
    arrays.update(state=q, target=target, ids=data.ids(row))
    check_part(row, arrays)
    record = dict(**identity(plan, row), rgb=array_sha(rgb), pads=array_sha(pads),
                  state=array_sha(q), target=array_sha(target))
    if row["split"] == "train":
        record["pads_file_sha256"] = save_arrays(folder / calibration, dict(pads=pads))
    if row["seed"] == PROBE:
        packets = data.replay_inputs(q, rgb, pads)
        record["reference"] = data.check_reference(tok, net, rest, scale, packets)
        record["comparisons"] = data.check_replay(vm, net, rest, scale, packets, arrays)
        record["replay_sha256"] = save_arrays(folder / "replay.npz", packets)
    record["sha256"] = save_arrays(folder / part, arrays)
    publish(folder / evidence, record)


def checked_record(folder, plan, row):
    part, evidence, calibration = filenames(row)
    rec = read(folder / evidence)
    require(all(rec[k] == v for k, v in identity(plan, row).items())
            and sha(folder / part) == rec["sha256"], "shard identity " + part)
    if row["split"] == "train":
        require(sha(folder / calibration) == rec["pads_file_sha256"], "calibration evidence " + part)
    if row["seed"] == PROBE:
        require(sha(folder / "replay.npz") == rec["replay_sha256"] and rec["reference"]["exact"]
                and [a["t"] for a in rec["comparisons"]] == list(TICKS), "probe identity")
    return rec


def build(root, cache, tok, shard, shards, batch):
    import av
    import cv2
    import h5py
    import transformers
    from tacloop.video_memory import VideoMemory
    from tacmind_features import jepa_sha

    folder = cache / TASK
    stamp = folder / "workers" / f"{shard}.json"
    require(0 <= shard < shards and not (folder / "complete.json").exists()
            and not stamp.exists(), "closed or invalid shard")
    plan, sensor = plan_for(root, tok, shards, batch, os.environ.get("CASR_GIT_REVISION", ""))
    require(jepa_sha() == plan["jepa"], "wrong JEPA weights or config")
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "need one visible BF16 GPU")
    dev = torch.device("cuda:0")
    share_json(folder / "plan.json", plan)
    sensor_sha = save_sensor(folder / "sensor.pt", sensor)
    torch.manual_seed(0)
    vm = VideoMemory(t_slots=2).eval().requires_grad_(False).to(dev)
    net, rest, scale = sensors.load_sensor(folder / "sensor.pt", dev)
    info = dict(shard=shard, plan_sha256=sha(folder / "plan.json"), sensor_sha256=sensor_sha,
                gpu=os.environ.get("CASR_GPU_UUID", os.environ.get("CUDA_VISIBLE_DEVICES")),
                device=torch.cuda.get_device_name(dev), pid=os.getpid(), torch=str(torch.__version__),
                cuda=torch.version.cuda, transformers=transformers.__version__, av=av.__version__,
                numpy=np.__version__, cv2=cv2.__version__, h5py=h5py.__version__,
                matmul=torch.get_float32_matmul_precision(), rows=[])
    print("BUILD", json.dumps(info), flush=True)
    start = time.monotonic()
    for row in plan["rows"][shard::shards]:
        receipt = folder / filenames(row)[1]
        if receipt.exists():
            checked_record(folder, plan, row)
        else:
            materialize(root, folder, plan, row, tok, vm, net, rest, scale)
        info["rows"].append([row["seed"], sha(receipt)])
        print("READY", shard, row["seed"], row["count"], round(time.monotonic() - start, 2), flush=True)
    info.update(seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated(dev))
    publish(stamp, info)
    print("SHARD COMPLETE", shard, sha(stamp), flush=True)


def checked_workers(folder, plan, sensor_sha):
    plan_sha = sha(folder / "plan.json")
    workers = {}
    for i in range(plan["shards"]):
        path = folder / "workers" / f"{i}.json"
        record = read(path)
        rows = plan["rows"][i::plan["shards"]]
        require(record["shard"] == i and record["plan_sha256"] == plan_sha
                and record["sensor_sha256"] == sensor_sha and record["rows"] ==
                [[r["seed"], sha(folder / filenames(r)[1])] for r in rows],
                f"missing or changed records in worker {i}")
        workers[str(i)] = sha(path)
    return workers


def collect(folder, plan, sensor):
    """Reopen every part. Keep only the smaller audit arrays in host memory."""
    shards, pads = [], []
    groups = {s: {k: [] for k in ("state", "target", "ids")} for s in ("train", "val")}
    for row in plan["rows"]:
        record = checked_record(folder, plan, row)
        part, _, calibration = filenames(row)
        with np.load(folder / part, allow_pickle=False) as f:
            a = {k: f[k] for k in f.files}
        check_part(row, a)
        require(array_sha(a["state"]) == record["state"] and array_sha(a["target"]) == record["target"],
                "state or action drift")
        for k, xs in groups[row["split"]].items():
            xs.append(a[k])
        del a
        if row["split"] == "train":
            with np.load(folder / calibration, allow_pickle=False) as f:
                x = f["pads"]
            require(x.shape == (row["frames"], 2, 28, 16) and x.dtype == np.uint8
                    and record["pads"] == array_sha(x), "incomplete calibration")
            pads.append(x)
        shards.append(dict(file=part, sha256=record["sha256"], split=row["split"], n=row["count"]))
    calibration = data.audit_calibration(np.concatenate(pads), sensor)
    require(calibration["pads_sha256"] == TRAIN_PADS, "native train pad order or bytes changed")
    splits = {}
    for split, group in groups.items():
        values = {k: np.concatenate(xs) for k, xs in group.items()}
        hashes = {k: array_sha(v) for k, v in values.items()}
        require(len(values["ids"]) == plan["n" + split] and
                all(hashes[k] == h for k, h in EXPECTED[split].items()), "wrong windows for " + split)
        splits[split] = hashes
        if split == "train":
            norm = statistics(values["state"], values["target"])
            hashes["norm"] = {k: v.tolist() for k, v in norm.items()}
            hashes["stats_sha256"] = digest(hashes["norm"])
    return shards, calibration, splits


def reduce_cache(root, cache, tok, *, verify=False):
    folder = cache / TASK
    output = folder / "complete.json"
    require(verify or not output.exists(), "already sealed")
    plan = read(folder / "plan.json")
    expected, sensor = plan_for(root, tok, plan["shards"], plan["batch"], plan["revision"])
    require(plan == expected, "catalogue, calibration, weights or code changed")
    sensor_sha = verify_sensor(folder / "sensor.pt", sensor)
    net, rest, scale = sensors.load_sensor(folder / "sensor.pt", "cpu")
    workers = checked_workers(folder, plan, sensor_sha)
    probe = next(r for r in plan["rows"] if r["seed"] == PROBE and r["split"] == "val")
    q, _, rgb, pads = data.read_episode(root, probe, plan["spec"], replay_only=True)
    packets = data.replay_inputs(q, rgb, pads)
    compare_arrays(folder / "replay.npz", packets)
    reference = data.check_reference(tok, net, rest, scale, packets)
    shards, calibration, splits = collect(folder, plan, sensor)
    result = dict(task=TASK, format=FORMAT, ntrain=NTRAIN, nval=NVAL, split_sha256=native.SPLIT,
                  sensor_sha256=sensor_sha, replay_sha256=sha(folder / "replay.npz"),
                  plan_sha256=sha(folder / "plan.json"), revision=plan["revision"],
                  shards=shards, metadata=dict(workers=workers, splits=splits, calibration=calibration,
                  cpu_reference=reference, probe=read(folder / filenames(probe)[1]),
                  evidence="evidence/partNNN.json", hz=20, max_steps=552, action_offset=0,
                  state_dim=9, horizon=16, ae=plan["ae"], jepa=plan["jepa"],
                  clocks="20 Hz pre-action rows, 100 Hz substeps, no separate image exposure timestamps"))
    if verify:
        require(read(output) == result, "sealed manifest changed")
    else:
        publish(output, result)
    print("VERIFIED" if verify else "SEALED", sha(output), NTRAIN, NVAL, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    for name in ("audit", "build", "reduce", "verify"):
        p = commands.add_parser(name)
        p.add_argument("--root", type=Path, required=True, help="native root containing hdf5 and cache_v1")
        p.add_argument("--tok", type=Path, help="defaults to ROOT/extras/runs/tactile_ae_v3.pt")
        if name != "audit":
            p.add_argument("--cache", type=Path, required=True, help="parent of new recog07 directory")
        if name == "build":
            p.add_argument("--shard", type=int, required=True, help="zero-based assigned worker")
            p.add_argument("--shards", type=int, required=True)
            p.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    import cv2
    cv2.setNumThreads(1)
    tok = args.tok or args.root / "extras/runs/tactile_ae_v3.pt"
    if args.op == "audit":
        print(json.dumps(data.audit(args.root, tok), indent=2, allow_nan=False))
    elif args.op == "build":
        build(args.root, args.cache, tok, args.shard, args.shards, args.batch)
    else:
        reduce_cache(args.root, args.cache, tok, verify=args.op == "verify")


if __name__ == "__main__":
    main()
