"""Prepare FR3 ACT/DP image banks using exactly the archived dit02 decision grid.

Only named development records are opened. Camera 1 is the fixed high view
(the generic model key for this slot is 'wrist'). Pads are the original
tactile_left/right image planes used in dit02, not AE or *_aug_diff features.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np

from fr3_subtasks import (TASKS, archive_signature, layout, read_index, sha,
                          source_check, vectors, write)

INDEX_SHA = "0834bfc531eb9a550c7133a831010ba208aa74278ee66d107bb1bb964743e53f"
SENSORS = ("cam_front", "cam_high", "tactile_left", "tactile_right")
SHAPES = {"rgb": (2, 2, 256, 256, 3), "tactile": (2, 2, 256, 256)}
OBS = (-1, 0)
COMMAND = tuple(range(1, 17))
ORDER = ("draw", "dispense", "gauze", "cap")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def digest_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def read_reference(root):
    require(sha(root / "index.json") == INDEX_SHA, "expected original dit02 FR3 index")
    return read_index(root)


def align(q, stamps, bounds):
    """Adjacent physical observations, then 16 future absolute *commands*."""
    j, t = stamps.T
    edges = np.asarray(bounds)
    require(np.all((j >= 0) & (j < len(edges)-1)), "invalid segment id")
    require(np.all((t-31 >= edges[j]) & (t+16 < edges[j+1])), "cross-segment window")
    state = q["state"][t[:, None] + OBS]
    target = q["action"][t[:, None] + COMMAND]
    require(state.shape == (len(t), 2, 8) and target.shape == (len(t), 16, 8)
            and np.isfinite(state).all() and np.isfinite(target).all(), "invalid FR3 arrays")
    return state, target


def mapping(index):
    """Plan independent non-overlapping ranges in the archived episode order."""
    ids = {task: [] for task in TASKS}
    offsets = {task: 0 for task in TASKS}
    ranges = {}
    for split in ("train", "val"):
        for name in index["split"][split]:
            items = ranges[name] = {}
            stamps = layout(index["records"][name])
            for j, task in enumerate(TASKS):
                times = stamps[stamps[:, 0] == j, 1]
                if len(times):
                    start = offsets[task]
                    offsets[task] += len(times)
                    items[task] = (start, offsets[task])
                    ids[task].extend((int(name[2:]), int(t)) for t in times)
        for task in TASKS:
            expected = sum(index["totals"][s][task]["windows"]
                           for s in (("train",) if split == "train" else ("train", "val")))
            require(offsets[task] == expected, "wrong FR3 split size")
    return ranges, {k: np.asarray(v, dtype="i8") for k, v in ids.items()}


def frames(archive, key, times, n):
    """Stream each compressed NPY once through its CRC. Keep adjacent rows only."""
    suffix = (2, 256, 256, 3) if key == "cams" else (2, 224, 128)
    stride = int(np.prod(suffix))
    out = np.empty((len(times), *suffix), np.uint8)
    require(0 <= times[0] and times[-1] < n and np.all(np.diff(times) > 0),
            "invalid FR3 image index")
    with archive.open(key + ".npy") as f:
        version = np.lib.format.read_magic(f)
        read = {(1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, order, dtype = read(f)
        require(not order and shape == (n, *suffix) and dtype == np.uint8,
                "invalid FR3 image component")
        start = 0
        for i in range(0, n, 64):
            end = min(i + 64, n)
            a = np.frombuffer(f.read(stride * (end-i)), dtype=np.uint8).reshape(end-i, *suffix)
            stop = np.searchsorted(times, end)
            out[start:stop] = a[times[start:stop]-i]
            start = stop
        require(start == len(times) and not f.read(1), "image length changed")
    return out


def check_sensors(source, name, t, rgb, tactile):
    """Check the first decision against original sensor columns, including order."""
    import pyarrow.parquet as pq
    from PIL import Image
    number = int(name[2:])
    dataset, local = ("lt", number) if number < 20 else ("long", number - 20)
    path = source / (dataset+"_lerobot_v21") / "data/chunk-000" / f"episode_{local:06d}.parquet"
    keys = ["observation.images."+s for s in SENSORS]
    tab = next(pq.ParquetFile(path).iter_batches(batch_size=t+1, columns=keys, use_threads=False))
    source_hashes = {}
    for i, k in enumerate(keys):
        b = tab[k][t].as_py()
        raw = b["bytes"] if isinstance(b, dict) else b
        with Image.open(io.BytesIO(raw)) as im:
            require(im.size == ((640, 480) if i < 2 else (400, 700)), "unexpected source size")
            dim = (256, 256) if i < 2 else (128, 224)
            x = np.asarray(im.convert("RGB").resize(dim, Image.Resampling.BILINEAR))
        if i < 2:
            np.testing.assert_array_equal(rgb[i], x)
        else:
            np.testing.assert_array_equal(tactile[i-2], x[..., 0])
        source_hashes[k] = hashlib.sha256(raw).hexdigest()
    return dict(t=t, sha256=source_hashes)


def resize_pads(images):
    import cv2
    require(images.dtype == np.uint8 and images.shape[1:] == (2, 224, 128), "wrong pad planes")
    output = np.empty((len(images), 2, 256, 256), np.uint8)
    for row, out in zip(images, output):
        for x, y in zip(row, out):
            cv2.resize(x, (256, 256), dst=y, interpolation=cv2.INTER_AREA)
    return output


def prepare_episode(out, root, source, archive, name, rec, ranges, feature_sha):
    import cv2
    cv2.setNumThreads(1)
    receipt = out / "checks" / (name+".json")
    path = archive / (name + ".npz")
    require(rec["split"] in ("train", "val") and archive_signature(path) == rec["archive"],
            f"unexpected source for {name}")
    if receipt.exists():
        evidence = json.loads(receipt.read_text())
        require(evidence["feature"] == feature_sha, f"feature changed at {name}")
        for task, (a, b) in ranges.items():
            for key, h in evidence["checks"][task].items():
                x = np.load(out/task/(key+".npy"), mmap_mode="r", allow_pickle=False)
                require(digest_array(x[a:b]) == h, f"corrupt partial result {name}/{task}/{key}")
        return name
    q = vectors(path)
    source_check(source, name, q)
    stamps = layout(rec)
    proof = dict(split=rec["split"], feature=feature_sha, checks={},
                 components=rec["archive"], windows=len(stamps))
    if len(stamps):
        state, target = align(q, stamps, rec["bounds"])
        feature = root / "features" / (name+".npz")
        require(sha(feature) == feature_sha, "dit02 feature archive mismatch")
        with np.load(feature, allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["ids"], stamps)
            np.testing.assert_array_equal(ref["condition"][:, :8], state[:, 1])
            np.testing.assert_array_equal(ref["target"], target)
            np.testing.assert_array_equal(ref["anchor"], q["action"][stamps[:, 1]])
        t = (stamps[:, 1:2] + OBS).ravel()
        with ZipFile(path) as zipfile:
            rgb = frames(zipfile, "cams", t, rec["frames"])
            raw = frames(zipfile, "tactile", t, rec["frames"])
        proof["sensor_identity"] = check_sensors(source, name, int(t[1]), rgb[1], raw[1])
        values = dict(rgb=rgb.reshape(-1, *SHAPES["rgb"]),
                      tactile=resize_pads(raw).reshape(-1, *SHAPES["tactile"]),
                      state=state, target=target)
        del raw
        pos = 0
        for task, (a, b) in ranges.items():
            require((stamps[pos:pos+b-a, 0] == TASKS.index(task)).all(), "segment order")
            checked = proof["checks"][task] = {}
            for key, rows in values.items():
                arr = np.load(out/task/(key+".npy"), mmap_mode="r+", allow_pickle=False)
                selected = rows[pos:pos+b-a]
                arr[a:b] = selected
                checked[key] = digest_array(selected)
                del arr
            pos += b-a
        require(pos == len(stamps), "unwritten FR3 rows")
    write(receipt, proof)
    return name


def setup(out, root):
    index = read_reference(root)
    ranges, ids = mapping(index)
    feat = root / "features"
    complete = json.loads((feat/"complete.json").read_text())
    require(complete["manifest"] == sha(feat/"manifest.json") and
            json.loads((feat/"manifest.json").read_text())["index"] == INDEX_SHA and
            set(complete["files"]) == {name for name, rows in ranges.items() if rows},
            "dit02 frozen reference mismatch")
    lock = dict(index_sha256=INDEX_SHA, features=sha(feat / "complete.json"),
                builder=sha(__file__), sensors=list(SENSORS), offsets=list(OBS),
                label=list(COMMAND), version=1)
    if not out.exists():
        out.mkdir(parents=True)
        (out/"checks").mkdir()
        for file in ("index.json", "segments.csv"):
            shutil.copyfile(root/file, out/file)
        for task in ORDER:
            folder = out/task
            folder.mkdir()
            for key, shape in {**SHAPES, "state": (2, 8), "target": (16, 8)}.items():
                arr = np.lib.format.open_memmap(
                    folder/(key+".npy"), mode="w+", dtype=np.uint8 if key in SHAPES else np.float32,
                    shape=(len(ids[task]), *shape))
                del arr
        write(out/"builder.json", lock)
    require(json.loads((out/"builder.json").read_text()) == lock, "different cache preparation")
    read_reference(out)
    return index, ranges, ids, complete["files"]


def finalize(out, root, index, task, ids):
    import cv2
    dst = out / task
    if (dst/"manifest.json").exists():
        for k, h in json.loads((dst/"manifest.json").read_text())["sha256"].items():
            require(sha(dst/k) == h, "changed FR3 cache file")
        return
    reference = root / "models/dit02" / task
    old = json.loads((reference / "vision_s0/manifest.json").read_text())
    nt = index["totals"]["train"][task]["windows"]
    nv = index["totals"]["val"][task]["windows"]
    require(old["index_sha256"] == INDEX_SHA and old["split_sha256"] == digest(index["split"])
            and old["feature_sha256"] == sha(root/"features/complete.json")
            and old["validation_sha256"] == sha(reference/"validation.npz")
            and len(ids) == nt+nv, "dit02 protocol mismatch")
    state, target = (np.load(dst/(k+".npy"), allow_pickle=False) for k in ("state", "target"))
    with np.load(reference/"validation.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["ids"], ids[nt:])
        np.testing.assert_array_equal(ref["target"], target[nt:])
        np.testing.assert_array_equal(ref["hold_state"][:, 0], state[nt:, 1])
    arrays = dict(ids=ids, state=state, target=target)
    if not (dst/"windows.npz").exists():
        with (dst/"windows.npz").open("xb") as f:
            np.savez(f, **arrays)
    else:
        with np.load(dst/"windows.npz", allow_pickle=False) as old_bank:
            for k, x in arrays.items():
                np.testing.assert_array_equal(old_bank[k], x)
    hashes = {k: sha(dst/k) for k in ("windows.npz", "rgb.npy", "tactile.npy")}
    manifest = dict(task=task, train=nt, val=nv, sha256=hashes, index_sha256=INDEX_SHA,
                    split_sha256=digest(index["split"]), features=old["feature_sha256"],
                    checks=digest({p.name: sha(p) for p in (out/"checks").glob("*.json")}),
                    builder_sha256=sha(out/"builder.json"), reference_sha256=old["validation_sha256"],
                    sensors=list(SENSORS), obs=list(OBS), label=list(COMMAND), cv2=cv2.__version__,
                    tactile="PIL RGB bilinear 128x224 channel 0, cv2 INTER_AREA 256x256, broadcast RGB",
                    rgb="PIL RGB bilinear 256x256", numpy=np.__version__)
    write(dst/"manifest.json", manifest)
    print("READY", task, nt, nv, sha(dst / "manifest.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "source", "archive", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    index, ranges, ids, features = setup(args.out, args.root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(prepare_episode, args.out, args.root, args.source, args.archive,
                            name, index["records"][name], rows, features.get(name))
                for name, rows in ranges.items()]
        try:
            for i, job in enumerate(as_completed(jobs), 1):
                print(i, len(jobs), job.result(), flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    for task in ORDER:
        finalize(args.out, args.root, index, task, ids[task])


if __name__ == "__main__":
    main()
