"""Optional CPU-only FR3 transport. Reuse the two lossless VT RGB rows per window.

Copy the remaining unique camera frames as the original JPEG streams. Keep the
float32 pre-AE pad means, with no new pixel quantization. Never enumerate raw
files. All keys and boundaries are derived from the pinned dit02 split.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fr3_subtasks import TASKS, archive_signature, frame_ids, sha, vectors
from fr3_vt_data import INDEX_SHA, mapping, read_reference, require

CAMERAS = ("cam_front", "cam_high")
AGES = np.arange(31, 0, -2)
AE_SHA = "8c6c1edc882cae8db890e3fd0951c56669512ed66c8d24c6f64a49540b714cf9"


def array_sha(a):
    return sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def publish(path, write):
    """A completed file is never replaced, including in a race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def save_json(path, data):
    blob = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    publish(path, lambda f: f.write(blob))


def missing_times(t):
    # The historical ACT/DP banks store native t-1 and t at every decision.
    return np.setdiff1d(t[:, None] - AGES, t - 1)


def pooled(pads):
    import torch
    from torch.nn.functional import avg_pool2d

    require(pads.dtype == np.uint8 and pads.shape[1:] == (2, 224, 128), "pad layout")
    result = np.empty((len(pads), 2, 28, 16), np.float32)
    for start in range(0, len(pads), 128):
        y = torch.as_tensor(np.ascontiguousarray(pads[start:start+128])).float().div_(255)
        result[start:start+128] = avg_pool2d(y, 8).numpy()
    return result


def jpeg_rows(pf, times):
    """Read only authorized row groups. No decoding or lossy re-encoding."""
    wanted = ["observation.images." + c for c in CAMERAS]
    blob = bytearray()
    offsets = [0]
    start = 0
    for group in range(pf.num_row_groups):
        stop = start + pf.metadata.row_group(group).num_rows
        lo, hi = np.searchsorted(times, [start, stop])
        if hi > lo:
            tab = pf.read_row_group(group, columns=wanted, use_threads=False)
            columns = [tab[k].combine_chunks().field("bytes") for k in wanted]
            for i in times[lo:hi] - start:
                for col in columns:
                    value = col[int(i)].as_py()
                    require(value.startswith(b"\xff\xd8") and value.endswith(b"\xff\xd9"), "bad JPEG")
                    blob.extend(value)
                    offsets.append(len(blob))
        start = stop
    require(len(offsets) == 2 * len(times) + 1, "missing sensor image")
    return np.frombuffer(blob, np.uint8), np.asarray(offsets, dtype=np.int64)


def decode_pair(blob, offsets, i):
    from PIL import Image

    images = []
    for j in (2*i, 2*i+1):
        with Image.open(io.BytesIO(blob[offsets[j]:offsets[j+1]])) as im:
            require(im.size == (640, 480), "bad FR3 RGB dimensions")
            images.append(np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)))
    return np.stack(images)


def parquet(root, name, q):
    import pyarrow.parquet as pq

    number = int(name[2:])
    sub, index = ("lt", number) if number < 20 else ("long", number - 20)
    pf = pq.ParquetFile(root/(sub+"_lerobot_v21")/"data/chunk-000"/f"episode_{index:06d}.parquet")
    columns = ["frame_index", "source_timestamp", "observation.state", "action",
               "observation.gripper_state_raw"]
    tab = pf.read(columns=columns, use_threads=False)
    clock = tab["source_timestamp"].to_numpy()
    np.testing.assert_array_equal(tab["frame_index"].to_numpy(), np.arange(len(q["state"])))
    for key, field in (("state", "observation.state"), ("action", "action")):
        np.testing.assert_array_equal(tab[field].combine_chunks().values.to_numpy().reshape(-1, 8), q[key])
    grip = tab["observation.gripper_state_raw"].to_numpy().astype(np.float64)
    np.testing.assert_allclose(q["state"][:, 7], np.clip(1 - grip / 10000, 0, 1), atol=6e-8, rtol=0)
    require(np.all(np.diff(clock) > 0), "acquisition time reversal")
    return pf, clock


def train_coarse(dest, raw):
    # Stage I computed the spatial mean *before* /255. A 64-pixel uint8
    # sum fits uint16 and is exactly representable in float32.
    for pos in range(0, len(raw), 128):
        x = raw[pos:pos+128].reshape(-1, 2, 28, 8, 16, 8)
        dest[pos:pos+128] = x.sum((3, 5), dtype=np.uint16).astype("f") / 64 / 255


def check_calibration(coarse, ae, names):
    import torch

    require(sha(ae) == AE_SHA, "wrong frozen AE")
    ck = torch.load(ae, map_location="cpu", weights_only=True)
    rest = coarse.mean(0)
    coarse -= rest
    scale = float(coarse.std()) + 1e-6
    np.testing.assert_array_equal(ck["rest"].reshape(2, 28, 16).numpy(), rest)
    np.testing.assert_allclose(scale, ck["scale"], atol=2e-8, rtol=0)
    return dict(rest_sha256=array_sha(rest), scale=scale, checkpoint_scale=ck["scale"],
                ae_sha256=AE_SHA, episodes=len(names), frames=len(coarse),
                sorted_train_sha256=sha256(json.dumps(names).encode()).hexdigest())


def extract(args):
    import torch

    torch.set_num_threads(1)
    idx = read_reference(args.index)
    ranges, ids = mapping(idx)
    tasks = args.tasks
    require(len(set(tasks)) == len(tasks), "repeated task")
    train = sorted(idx["split"]["train"])
    banks = {}
    for task in tasks:
        folder = args.vt / task
        with np.load(folder / "windows.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"], ids[task])
        rgb = np.load(folder / "rgb.npy", mmap_mode="r", allow_pickle=False)
        require(rgb.shape == (len(ids[task]), 2, 2, 256, 256, 3) and rgb.dtype == np.uint8,
                "expected the original VT bank")
        banks[task] = rgb
    if args.audit_calibration:
        coarse = np.empty((sum(idx["records"][k]["frames"] for k in train), 2, 28, 16), "f")
    signature = dict(tasks=tasks, index_sha256=INDEX_SHA, source_sha256=sha(__file__),
                     calibration=args.audit_calibration)
    header = args.out / "plan.json"
    if header.exists():
        require(json.loads(header.read_text()) == signature, "different prior transport plan")
    else:
        save_json(header, signature)
    n = size = 0
    files = {}
    for name in train + idx["split"]["val"]:
        rec = idx["records"][name]
        todo = [k for k in tasks if k in ranges[name]]
        if not todo and not (args.audit_calibration and name in train):
            continue
        path = args.raw / (name + ".npz")
        require(archive_signature(path) == rec["archive"], "invalid raw components " + name)
        q = vectors(path)
        pf, clock = parquet(args.source, name, q)
        with np.load(path, allow_pickle=False) as z:
            pads = z["tactile"]
        require(len(pads) == rec["frames"], "bad touch length")
        if args.audit_calibration and name in train:
            train_coarse(coarse[n:n+len(pads)], pads)
            n += len(pads)
        for task in todo:
            a, b = ranges[name][task]
            j = TASKS.index(task)
            times = frame_ids(*rec["bounds"][j:j+2])
            np.testing.assert_array_equal(times, ids[task][a:b, 1])
            relative = task + "/" + name + ".npz"
            dst = args.out / relative
            receipt = dst.with_suffix(".json")
            if not receipt.exists():
                first, stop = int(times[0]-31), int(times[-1])+1
                extra = missing_times(times)
                jpeg, offsets = jpeg_rows(pf, extra)
                vt = banks[task][a:b]
                probe, ptr = jpeg_rows(pf, times[:1, None].ravel() + [-1, 0])
                for i in (0, 1):
                    np.testing.assert_array_equal(decode_pair(probe, ptr, i), vt[0, i])
                payload = dict(ids=ids[task][a:b], times=extra, jpeg=jpeg, offsets=offsets,
                               state=q["state"][times], target=q["action"][times[:, None]+np.arange(1, 17)],
                               touch=pooled(pads[first:stop]), clock=clock[first:stop])
                require(size + sum(x.nbytes for x in payload.values()) + 65536 <= args.limit_bytes,
                        "transport quota reached")
                if not dst.exists():
                    publish(dst, lambda f: np.savez(f, **payload))
                else:
                    with np.load(dst, allow_pickle=False) as old:
                        for k, v in payload.items():
                            np.testing.assert_array_equal(old[k], v)
                save_json(receipt, dict(sha256=sha(dst), bytes=dst.stat().st_size,
                                        vt_sha256=array_sha(vt), start=a, stop=b,
                                        frames=len(extra), split=rec["split"]))
            row = json.loads(receipt.read_text())
            require(row["bytes"] == dst.stat().st_size, "incomplete transfer file")
            files[relative] = row
            size += row["bytes"]
        print("checked", name, "pack bytes", size, "train frames", n, flush=True)
    if args.audit_calibration:
        require(n == len(coarse), "missing calibration frames")
        audit = check_calibration(coarse, args.ae, train)
        save_json(args.out/"calibration.json", audit)
        print("calibration", audit, flush=True)
    save_json(args.out/"complete.json", dict(**signature, files=files, bytes=size))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "raw", "source", "vt", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=TASKS, required=True)
    p.add_argument("--limit-bytes", type=int, default=15_900_000_000)
    p.add_argument("--audit-calibration", action="store_true")
    p.add_argument("--ae", type=Path)
    args = p.parse_args()
    if args.audit_calibration and not args.ae:
        p.error("--audit-calibration requires --ae")
    extract(args)


if __name__ == "__main__":
    main()
