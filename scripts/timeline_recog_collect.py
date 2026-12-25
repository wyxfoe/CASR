"""Build an uncropped, configuration-independent event cache from allowed Recog 07 sources."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

import cv2
import numpy as np

from timeline_recog_inputs import (
    BASE, BENCH, CAMERAS, CAPS, METHOD_SHA, PADS, PROTOCOL_SHA, check, check_hash,
    decode_h264, decode_zip, json_at, load_dev, load_expert, plan, require_cpu,
    sha, write_csv, write_json, write_npz,
)


def spans(x, minimum=1):
    edges = np.diff(np.r_[0, np.asarray(x, np.int8), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(edges == 1).tolist(),
                                   np.flatnonzero(edges == -1).tolist()) if b-a >= minimum]


def contacts(gel):
    """Omit prehistory ending at frame zero. Output inclusive episode-relative 10 ms ticks."""
    active = np.any(gel[1:] != 0, axis=-1).reshape(-1, 2, len(CAPS))
    events = []
    for j, cap in enumerate(CAPS):
        load = active[:, :, j]
        merged = []
        for a, b in spans(load.any(1), 5):
            if merged and a-merged[-1][1] < 10:
                merged[-1] = merged[-1][0], b
            else:
                merged.append((a, b))
        for a, b in merged:
            both = spans(load[a:b].all(1), 5)
            events.append(dict(cap=cap, first_touch_tick=a+1, confirm_tick=a+5,
                               last_tick=b, bilateral_tick=a+1+both[0][0] if both else None))
    return sorted(events, key=lambda e: (e["first_touch_tick"], e["last_tick"], e["cap"]))


def policy_pad(a):
    return cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (16, 28), interpolation=cv2.INTER_AREA)


def cache_sensors(info, data, streams, out):
    n, events = info["n_frames"], info["events"]
    if not info["has_rgb"]:
        return
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    for e in events:
        keep[e["start"]:e["stop"]] = True
    indices = np.cumsum(keep)-1
    selected = {}
    data["touch"] = np.empty((n, 2, 28, 16), np.uint8)
    data["pad_crc32"] = np.empty((n, 2), np.uint32)
    for key in CAMERAS+PADS:
        is_pad = key in PADS
        shape = (240, 320, 3) if is_pad else (448, 448, 3)
        arr = np.empty((int(keep.sum()), *shape), np.uint8)
        mask = np.ones(n, bool) if is_pad else keep
        source = (decode_zip(streams, key, mask) if info["split"] == "dev"
                  else decode_h264(streams[key], mask))
        seen = []
        for t, a in source:
            check(a.shape == shape and a.dtype == np.uint8, key)
            if keep[t]:
                arr[indices[t]] = a
            if is_pad:
                j = PADS.index(key)
                data["touch"][t, j] = policy_pad(a)
                data["pad_crc32"][t, j] = zlib.crc32(np.ascontiguousarray(a))
            seen.append(t)
        check(seen == np.flatnonzero(mask).tolist(), "decode order")
        selected[key] = arr
        if not is_pad:
            data[key+"_initial"] = arr[0]
    info["decoded_rgb_pairs"] = int(keep.sum())
    for e in events:
        s = slice(indices[e["start"]], indices[e["stop"]-1]+1)
        check(s.stop-s.start == e["stop"]-e["start"], "discontinuous event")
        frames = np.arange(e["start"], e["stop"])
        target = out/"blind"/(e["blind_id"]+".npz")
        write_npz(target, frame=frames, **{k: a[s] for k, a in selected.items()})
        e["cache_sha256"] = sha(target)


def collect(args):
    root, run, out, job = args
    require_cpu()
    start = time.monotonic()
    tag = job["episode"].replace("/", "_")
    info_path = out/"numeric"/(tag+".json")
    if info_path.is_file():
        info = json_at(info_path)
        check(all(info[k] == v for k, v in job.items()), "changed job")
        check_hash(info_path.with_suffix(".npz"), info["numeric_sha256"])
        for e in info["events"]:
            if e["blind_id"]:
                check_hash(out/"blind"/(e["blind_id"]+".npz"), e["cache_sha256"])
        return info_path
    reader = load_dev if job["split"] == "dev" else load_expert
    info, data, streams = reader(root, run, job)
    events = contacts(data["gel"])
    check(events, f"no sustained event, retain denominator and audit {tag}")
    for order, event in enumerate(events, 1):
        frame = (event["first_touch_tick"]+4)//5
        uid = hashlib.sha256(f'{info["sha256"]}:{order}'.encode()).hexdigest()[:20]
        event.update(event_order=order, event_id=f'{job["episode"]}/e{order:02d}',
                     blind_id=uid if info["has_rgb"] else "",
                     start=max(0, frame-36), stop=min(info["n_frames"], frame+21))
    info["events"] = events
    cache_sensors(info, data, streams, out)
    data_path = info_path.with_suffix(".npz")
    write_npz(data_path, **data)
    info["numeric_sha256"] = sha(data_path)
    write_json(info_path, info)
    print("collected", tag, len(events), "events", round(time.monotonic()-start, 2), "s", flush=True)
    return info_path


def publish(out, paths, stage):
    files, sizes, index = [], {}, []
    for path in paths:
        info = json_at(path)
        part = info["split"]
        row = sizes.setdefault(part, dict(episodes=0, events=0, imaged=0, frames=0))
        row["episodes"] += 1
        row["events"] += len(info["events"])
        row["frames"] += info["n_frames"]
        files.extend([dict(file=str(path.relative_to(out)), sha256=sha(path)),
                      dict(file=str(path.with_suffix(".npz").relative_to(out)), sha256=info["numeric_sha256"])])
        for e in info["events"]:
            if not e["blind_id"]:
                continue
            row["imaged"] += 1
            cache = "blind/"+e["blind_id"]+".npz"
            files.append(dict(file=cache, sha256=e["cache_sha256"]))
            for t in range(e["start"], e["stop"]):
                index.append(dict(blind_id=e["blind_id"], frame=t, start=e["start"],
                                  stop=e["stop"], cache=cache))
    check(len({f["file"] for f in files}) == len(files), "duplicate output")
    name = "index.csv" if stage == "blind" else f"index_{stage}.csv"
    write_csv(out/"blind"/name, sorted(index, key=lambda r: (r["blind_id"], r["frame"])))
    manifest = stage+"_manifest.csv"
    write_csv(out/manifest, files)
    check(len({r["blind_id"] for r in index}) == sum(s["imaged"] for s in sizes.values()), stage)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write_json(out/f"READY_{stage}.json", dict(
        role="A", stage=stage, base=BASE, git=commit, protocol_sha256=PROTOCOL_SHA,
        method_sha256=METHOD_SHA, denominators=sizes,
        files={manifest:sha(out/manifest), "blind/"+name:sha(out/"blind"/name)},
        access="np.load(root / cache, allow_pickle=False). Keys frame, agentview, wristview, "
               "gsmini_left, gsmini_right. Frame axis first. All native RGB uint8 HWC. i = frame - start.",
        gaps=["No images in non-video development trajectories. Development RGB is archived JPEG.",
              "No annotations in this stage."]))
    print("published", stage, sizes, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"]).resolve()
    run, out = args.run.resolve(), args.out.resolve()
    check(out.is_relative_to(run/"recog"), "output root")
    os.environ["HDF5_PLUGIN_PATH"] = str(root/BENCH/"deps/hdf5plugin/plugins")
    check(not (out/"READY_blind.json").exists(), "already complete")
    jobs = plan(root, run)
    (out/"numeric").mkdir(parents=True, exist_ok=args.resume)
    (out/"blind").mkdir(parents=True, exist_ok=args.resume)
    paths = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in ("train", "dev", "val"):
            todo = [(root, run, out, j) for j in jobs if j["split"] == part]
            paths.extend(pool.map(collect, todo))
            if part == "train" and not (out/"READY_train_raw.json").is_file():
                publish(out, paths, "train_raw")
    publish(out, paths, "blind")


if __name__ == "__main__":
    main()
