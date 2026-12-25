"""One HDF5/Parquet queue. Decode distinct pad JPEGs in RAM, never unpack video."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time

import h5py
import numpy as np
from PIL import Image

from scripts.timeline_fr3_archive import (Archive, ROOT, STREAMS, atomic, check_cache_and_bank,
    groups, images, load, metadata, policy_image, read_numbers, require, save_json, sha, utc,
    verify_jpegs)


def tactile_score(jpegs):
    """Only the preceding 8 rows enter the lagged change. No unloaded template."""
    pooled = []
    previous = None
    for buf in jpegs:
        if previous is None or previous != buf:
            red = policy_image(buf, pad=True)
            small = red.astype("f4").reshape(28, 8, 16, 8).mean((1, 3))
        pooled.append(small)
        previous = buf
    data = np.stack(pooled)
    diff = data[8:] - data[:-8]
    diff -= np.median(diff, (1, 2), keepdims=True)
    scores = np.full(len(data), np.nan)
    scores[8:] = np.sqrt(np.square(diff).mean((1, 2)))
    return scores


def extract(archive, row, pool, version):
    ep = row["episode"]
    start, stop = row["start"], row["stop"]
    n = stop - start
    path = archive.out / "sensors" / (ep + ".npz")
    receipt = path.with_suffix(".json")
    if receipt.exists():
        found = json.loads(load(receipt))
        require(found["source"] == version and found["data_sha256"] == sha(path)
                and found["segment"] == row, "invalid or incompatible record " + ep)
        return found
    buffers = {k: [] for k in STREAMS}
    with open(row["parquet"], "rb", buffering=0) as f, h5py.File(row["hdf5_path"], "r") as h:
        meta, footer = metadata(f)
        nums = read_numbers(f, meta, row)
        np.testing.assert_array_equal(nums["frame_index"], np.arange(start, stop))
        np.testing.assert_array_equal(nums["episode_index"], np.full(n, row["local_index"]))
        np.testing.assert_array_equal(nums["index"], row["index_from"] + np.arange(start, stop))
        require(np.max(abs(nums["timestamp"] - np.arange(start, stop) / 30)) < 1e-4, "nominal drift")
        for k, key in (("source_timestamp", "meta/timestamps"), ("pose", "puppet/pose"),
                       ("gripper_state_raw", "puppet/gripper"), ("state", "puppet/joint"),
                       ("action", "gello/joint"), ("command", "gello/gripper_width")):
            ref = h[key][start:stop]
            if k == "gripper_state_raw":
                ref = ref[:, 0]
            want = nums["action"][:, 7] if k == "command" else nums[k]
            if k in ("state", "action"):
                want = want[:, :7]
            np.testing.assert_array_equal(want, ref)
        np.testing.assert_allclose(nums["state"][:, 7],
                                   np.clip(1 - nums["gripper_state_raw"].astype("d") / 10000, 0, 1),
                                   atol=3e-8, rtol=0)
        device = {k: str(v) for k, v in h["meta"].attrs.items() if "serial" in k}
        fields = []
        h.visititems(lambda k, v: fields.append(k) if isinstance(v, h5py.Dataset) else None)
        extra = {k: list(h["observations/images/" + k].attrs) for k in STREAMS}
        for rg, begin, lo, hi in groups(meta, row):
            for k in STREAMS:
                block = images(h, row, lo, hi, k)
                verify_jpegs(f, rg, begin, lo, hi, k, block)
                buffers[k].extend(block)
    provenance = check_cache_and_bank(archive, row, nums)
    jobs = [pool.submit(tactile_score, buffers[k]) for k in STREAMS[2:]]
    signatures = {}
    exif = {}
    for key, stream in buffers.items():
        require(len(stream) == n and all(s.startswith(b"\xff\xd8") and s.endswith(b"\xff\xd9")
                                        for s in stream), f"broken JPEG framing {ep} {key}")
        with Image.open(io.BytesIO(stream[0])) as im:
            exif[key] = list(im.getexif())
            require(im.size == ((640, 480) if key in STREAMS[:2] else (400, 700)), "raw size")
        signatures[key] = np.array([hashlib.sha256(buf).hexdigest() for buf in stream], dtype="S64")
    scores = dict(zip(("left", "right"), (j.result() for j in jobs)))
    data = dict(**nums, **signatures, **scores)
    atomic(path, lambda sink: np.savez(sink, **data))
    doc = dict(segment=row, source=version, data_sha256=sha(path), parquet_footer_sha256=footer,
               matching_jpegs=4 * n, timestamps=n, datasets=fields, sensor_attrs=extra,
               first_exif_keys=exif, serial=device, **provenance)
    save_json(receipt, doc)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="only the five training calibration examples")
    args = p.parse_args()
    a = Archive(args.out)
    selection = a.plan["training_pilot"] if args.pilot else a.allowed
    stage = "pilot" if args.pilot else "sensors"
    require(not (a.out / f"READY_{stage}.json").exists(), "stage already sealed")
    version = {k: sha(ROOT / "scripts" / f"timeline_fr3_{k}.py") for k in ("archive", "sensors")}
    start = time.monotonic()
    print(utc(), os.getpid(), subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
          version, flush=True)
    artifacts = []
    n = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, ep in enumerate(selection, 1):
            row = a.allowed[ep]
            if args.pilot:
                require(row["split"] == "train", "non-training calibration")
            doc = extract(a, row, pool, version)
            n += doc["timestamps"]
            print(i, ep, doc["timestamps"], n, round(time.monotonic() - start, 2), flush=True)
            artifacts.extend(a.out / "sensors" / (ep + "." + ext) for ext in ("npz", "json"))
    a.receipt(stage, artifacts, dict(segments=len(selection), rows=n, jpeg_pairs_checked=4*n),
              ["Recorder timestamps only. No independent camera or tactile exposure clock.",
               "ZIP image CRC metadata checked. Compressed full-episode image members not decoded."],
              source=version)


if __name__ == "__main__":
    main()
