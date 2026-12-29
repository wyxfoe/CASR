"""Single-writer Short bank. Recog 07 development catalogue only, no optimizer."""
from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

import numpy as np
import torch

import adaptive_recog_cache as native
import adaptive_recog_cache_data as data
import adaptive_sensors as sensors
from adaptive_plan import encoded, read, require, sha, digest
from recog07_freeze_train_data import PROBE, TICKS, atomic
from .features.cache_plan import short_plan, array_sha
from .spec import TASK


def put(path, body):
    if path.exists():
        require(path.read_bytes() == body, f"existing file differs {path.name}")
    else:
        with atomic(path) as f:
            f.write(body)


def sample(q, rgb, pads):
    rows = []
    for t in TICKS:
        obs = [(q[i], rgb[i], pads[i]) for i in range(max(0, t-31), t+1)]
        packet = sensors.pack_history(obs, visual_sampling="short")
        for actual, expected in ((packet["rgb"], rgb[np.maximum(np.arange(t-16,t+1),0)]),
                                 (packet["touch"], pads[np.maximum(np.arange(t-31,t+1),0)]),
                                 (packet["state"], q[t]), (packet["length"], min(31,t))):
            np.testing.assert_array_equal(actual, expected)
        rows.append(packet)
    return dict(ids=np.array([[PROBE, t] for t in TICKS], dtype=np.int64),
                **{k: np.stack([p[k] for p in rows]) for k in rows[0]})


@torch.no_grad()
def past_tokens(vm, rgb, device, batch=24):
    """Time pooling remains entirely in adaptive_sensors.visual_tokens."""
    video = torch.as_tensor(rgb, device=device)
    indices, _, length = sensors.window_indices(np.arange(len(rgb)), visual_sampling="short")
    past = np.zeros((len(rgb), 64, 1024), dtype=np.float16)
    for start in range(0, len(rgb), batch):
        use = np.arange(start, min(start+batch, len(rgb)))
        use = use[length[use] > 0]
        if use.size:
            ix = torch.as_tensor(indices[use, :-1], device=device)
            past[use] = sensors.visual_tokens(vm, video[ix]).cpu().numpy()
    return past


def materialize(row, shared, shard, source, cache, spec, vm, sensor, root):
    prior = source/shard["file"]
    dest = cache/shard["file"]
    trace = cache/"evidence"/(dest.stem+".json")
    require(sha(prior) == shard["sha256"] and prior.name == f"part{row['ordinal']:03d}.npz", "wrong Long shard")
    if trace.is_file():
        meta = read(trace)
        require(meta["input"] == shared and meta["long_sha256"] == shard["sha256"]
                and meta["sha256"] == sha(dest), "changed restart input or partial archive")
        return meta
    q, target, rgb, pads = data.read_episode(root, row, spec)
    for k, x in {"state":q, "target":target, "rgb":rgb, "pads":pads}.items():
        require(array_sha(x) == shared[k], "different source "+k)
    with np.load(prior, allow_pickle=False) as old:
        a = {k: old[k] for k in old.files if k != "past"}
    for k,x in (("state",q), ("target",target), ("ids",data.ids(row))):
        np.testing.assert_array_equal(a[k],x)
    common = {k: array_sha(x) for k,x in a.items()}
    a["past"] = past_tokens(vm, rgb, sensor[1].device)
    native.check_part(row, a)
    receipt = dict(input=shared, long_sha256=shard["sha256"], common=common, past=array_sha(a["past"]))
    if row["seed"] == PROBE:
        packets = sample(q, rgb, pads)
        receipt["comparisons"] = data.check_replay(vm, *sensor, packets, a)
        receipt["replay_sha256"] = native.save_arrays(cache/"replay.npz", packets)
    receipt["sha256"] = native.save_arrays(dest, a)
    native.compare_arrays(dest, a)
    put(trace, encoded(receipt))
    return receipt


def build(root, run):
    import cv2
    from tacloop.video_memory import VideoMemory
    from tacmind_features import jepa_sha
    cv2.setNumThreads(1)
    require(run.name.startswith("st44_45_") and os.environ.get("CASR_LEASE")
            and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "one leased GPU")
    source, folder = run/"cache"/TASK, run/"short/cache"/TASK
    (folder/"evidence").mkdir(parents=True, exist_ok=True)
    lock = (folder/"writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not (folder/"complete.json").exists(), "sealed bank")
    plan = short_plan(source)
    long = read(source/"complete.json")
    catalogue, rows, legacy, _ = data.sources(root, root/"extras/runs/tactile_ae_v3.pt")
    spec = catalogue["spec"]
    require(spec == read(source/"plan.json")["spec"] == legacy["spec"] and
            rows == read(source/"plan.json")["rows"] and len(rows)==90 and
            (plan["ntrain"],plan["nval"]) == (20933,2318) and
            sha(source/"sensor.pt")==plan["sensor_sha256"] and jepa_sha()==plan["jepa"],"source identities")
    plan.update(revision=os.environ["CASR_GIT_REVISION"], package=os.environ["CASR_PACKAGE_SHA256"],
                format="casr-st-short-v1", batch=24, action_offset=0, horizon=16, state_dim=9, no_vq=True)
    put(folder/"plan.json", encoded(plan))
    put(folder/"sensor.pt", (source/"sensor.pt").read_bytes())
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    vm = VideoMemory(t_slots=2).eval().requires_grad_(False).to(dev)
    sensor = sensors.load_sensor(folder/"sensor.pt",dev)
    shards, receipts = [], []
    print("START", plan["revision"], plan["package"], time.time(), flush=True)
    for row, shared, shard in zip(rows, plan["rows"], long["shards"], strict=True):
        rec = materialize(row, shared, shard, source, folder, spec, vm, sensor, root)
        receipts.append(digest(rec))
        shards.append(dict(shard, sha256=rec["sha256"]))
        print("SHARD", row["ordinal"], row["seed"], rec["sha256"], time.time(), flush=True)
    require(sha(folder/"replay.npz") == "737f8c8184f4b65fb1eebe7ebc6b767ce0758b545951dc9a4009ce550e6962a3",
            "different replay bytes from independent source reconstruction")
    complete = dict(format=plan["format"], task=TASK, ntrain=plan["ntrain"], nval=plan["nval"],
                    sensor_sha256=plan["sensor_sha256"], revision=plan["revision"], shards=shards,
                    split_sha256=plan["split_sha256"], replay_sha256=sha(folder/"replay.npz"),
                    plan_sha256=sha(folder/"plan.json"), visual_sampling="short",
                    metadata=dict(jepa=plan["jepa"], ae=plan["ae"], input=plan["long_bank_sha256"],
                                  evidence=receipts, train_stats_sha256=plan["train_stats_sha256"],
                                  camera_indices=[r["rgb_indices"] for r in plan["rows"]]))
    put(folder/"complete.json",encoded(complete))
    print("SEALED", sha(folder/"complete.json"), time.time(), flush=True)


if __name__ == "__main__":
    build(Path(os.environ["CASR_BASE"]), Path(os.environ["CASR_RUN"]))
