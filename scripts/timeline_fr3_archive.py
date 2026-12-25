"""Strictly bounded, read-only FR3 Dispense inputs and no-clobber receipts.

Run from the assigned worktree. This module never constructs a policy, reads a
test episode, or decodes an NPZ image stream (DEFLATE has no frame seeks).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from zipfile import ZipFile

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STREAMS = ("cam_front", "cam_high", "tactile_left", "tactile_right")
BASE = "d762fa1402af68149d91988470d711337334e54f"
INDEX = "runs/fr3_subtasks_20261217"
PIN = "8615a2738a18af1f717606ca9cbeb40d8843fa7da8bc83001d209199e056f39c"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return Path(path).read_text(encoding="utf8")


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, writer):
    """Link a fully flushed file into its final name, refusing replacements."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    try:
        tmp.chmod(0o444)
        os.link(tmp, path)
    finally:
        tmp.unlink()


def save_json(path, doc):
    raw = (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    atomic(path, lambda f: f.write(raw))


def table(path, rows, fields=None):
    def write(f):
        txt = io.TextIOWrapper(f, newline="", encoding="utf8")
        try:
            out = csv.DictWriter(txt, fieldnames=fields or list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
        finally:
            txt.detach()
    atomic(path, write)


def rows(path):
    with Path(path).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def grid(start, stop):
    # Build on the original absolute clock, including the endpoint t+16.
    return [t for t in range(31, stop, 8) if t - 31 >= start and t + 16 < stop]


def check_slice(start, stop, lo, hi):
    require(0 <= start <= lo < hi <= stop, f"crossing [{start}, {stop}) with [{lo}, {hi})")


def images(h5, row, lo, hi, channel):
    require(channel in STREAMS, "unexpected camera")
    check_slice(row["start"], row["stop"], lo, hi)
    ds = h5["observations/images/" + channel]
    require(len(ds) >= row["stop"] and ds.ndim == 1, "missing image rows")
    return [bytes(q) for q in ds[lo:hi]]


def policy_image(jpeg, pad=False):
    with Image.open(io.BytesIO(jpeg)) as im:
        require(im.size == ((400, 700) if pad else (640, 480)), "unexpected JPEG size")
        im = im.convert("RGB").resize((128, 224) if pad else (256, 256), Image.Resampling.BILINEAR)
        return np.asarray(im.getchannel(0) if pad else im)


def source_paths(x, name, record, meta):
    # Accept only the verified allow-list entry, never a user-supplied episode id.
    require(record["episode"] == name and record["split"] in ("train", "val")
            and record["reason"] == "included", "episode not authorized")
    eid = int(name[2:])
    batch, key = ("lt", eid) if eid < 20 else ("long", eid - 20)
    base = x.parent / (batch + "_lerobot_v21")
    orig = meta[batch][key]
    hdf5 = (x.parent if batch == "lt" else x.parent / "long") / orig["source_path"]
    require(hdf5.resolve().is_relative_to((x.parent / batch).resolve()), "HDF5 mapping escaped batch")
    require(int(orig.get("source_first_frame", 0)) == 0, "source shifted")
    return dict(**record, batch=batch, local_index=key,
                n=int(orig["length"]), index_from=int(orig["index_from"]),
                hdf5_path=str(hdf5), parquet=str(base / f"data/chunk-000/episode_{key:06d}.parquet"),
                cache=str(x.parent / "tac-loop/work/d1/cache_all" / (name + ".npz")))


class Archive:
    def __init__(self, out):
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "use CPU only")
        self.out = Path(out).resolve()
        self.x = Path(os.environ["CASR_EVIDENCE_REPO"]).resolve()
        self.bank = self.x / INDEX
        frozen = self.out / "annotation_protocol.json"
        require(sha(frozen) == PIN, "annotation freeze mismatch")
        self.plan = json.loads(load(frozen))
        run = self.out.parent
        for name, folder in (("protocol", run), ("configs", run), ("interface", self.out)):
            require(sha(folder / (name + ".json")) == self.plan[name + "_sha256"], "changed " + name)
        protocol = json.loads(load(run / "protocol.json"))
        require(protocol["base_git"] == BASE and sha(self.out / "instructions.md") == protocol["prompt_sha256"],
                "instruction or base mismatch")
        self.configs = {k: v for k, v in json.loads(load(run / "configs.json")).items() if v["fr3"]}
        require(list(self.configs) == protocol["timeline"]["domains"]["fr3"], "configuration mismatch")
        for name in ("index.json", "segments.csv"):
            require(sha(self.bank / name) == protocol["sources"][INDEX + "/" + name], "changed index")
        idx = json.loads(load(self.bank / "index.json"))
        require(idx["script"] == sha(ROOT / "scripts/fr3_subtasks.py")
                and idx["csv"] == sha(self.bank / "segments.csv")
                and idx["csv"] == sha(ROOT / "docs/results/casr_studies/data/boundaries.csv")
                and idx["video_offsets"] == [-30, -20, -10, 0]
                and (idx["history"], idx["horizon"], idx["stride"]) == (32, 16, 8), "legacy protocol")
        split = runpy.run_path(str(ROOT / "tacloop/splits.py"))["split_names"]
        tr, va, _ = split([f"ep{i:03d}" for i in range(218)])
        require((tr, va) == (idx["split"]["train"], idx["split"]["val"])
                and set(idx["records"]) == set(tr + va), "held-out or missing episodes")
        selected = [a for a in rows(self.bank / "segments.csv") if a["task"] == "dispense"]
        require(selected == protocol["allowed_fr3"]
                and [a["episode"] for a in selected] == tr + va, "allow-list mismatch")
        self.records = idx["records"]
        self.all_rows = selected
        allowed = {}
        for raw in selected:
            ep = raw["episode"]
            item = self.records[ep]
            require(raw["split"] == item["split"] == ("train" if ep in tr else "val"), "split mismatch")
            if raw["reason"] != "included":
                require(len(item["bounds"]) < 4 and raw["windows"] == "0", "unexpected exclusion")
                continue
            lo, hi, n = [int(raw[k]) for k in ("start", "stop", "windows")]
            ev = item["events"]
            require([lo, hi] == item["bounds"][2:4] == [ev["withdrawal"], ev["stand_release"] + 12]
                    and lo <= ev["over_gauze"] < ev["stand_release"] < hi <= item["frames"]
                    and len(grid(lo, hi)) == n > 0, "invalid segment " + ep)
            allowed[ep] = dict(raw, start=lo, stop=hi, windows=n, over_gauze=ev["over_gauze"],
                               stand_release=ev["stand_release"])
        require(len(allowed) == 189 and sum(q["windows"] for q in allowed.values()) == 14936,
                "incomplete original cohort")
        meta = {}
        for batch in ("lt", "long"):
            source = self.x.parent / (batch + "_lerobot_v21") / "meta"
            info = json.loads(load(source / "info.json"))
            require(info["fps"] == 30, "unexpected clock")
            for c in STREAMS:
                shape = info["features"]["observation.images." + c]["shape"]
                require(shape == ([480, 640, 3] if c in STREAMS[:2] else [700, 400, 3]), "sensor shape")
            meta[batch] = {int(m["episode_index"]): m for m in rows(source / "source_episodes.csv")}
        self.allowed = {ep: source_paths(self.x, ep, r, meta) for ep, r in allowed.items()}
        for ep, row in self.allowed.items():
            require(row["n"] == self.records[ep]["frames"], "length mismatch")
        self.features = json.loads(load(self.bank / "features/complete.json"))
        manifest = self.bank / "features/manifest.json"
        spec = json.loads(load(manifest))
        require(self.features["manifest"] == sha(manifest) and spec["index"] == sha(self.bank / "index.json")
                and spec["builder"] == idx["script"] and spec["ae"] == protocol["sources"]["runs/tactile_ae_v3.pt"]
                and spec["jepa"] == protocol["jepa"]["model.safetensors"], "feature provenance")

    def receipt(self, stage, files, denominators, gaps, **extra):
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        names = [str(Path(f).relative_to(self.out)) for f in files]
        doc = dict(stage=stage, role="B", created_utc=utc(), command=sys.argv, git=git,
                   base_commit=BASE, annotation_sha256=PIN, protocol_sha256=self.plan["protocol_sha256"],
                   configs_sha256=self.plan["configs_sha256"], denominators=denominators, gaps=gaps,
                   artifacts={n: sha(self.out / n) for n in names}, **extra)
        save_json(self.out / ("READY.json" if stage == "final" else f"READY_{stage}.json"), doc)
        return doc


def metadata(handle):
    # Avoid default footer prefetch, which could read the tail of another task.
    end = os.fstat(handle.fileno()).st_size
    length, magic = struct.unpack("<I4s", os.pread(handle.fileno(), 8, end - 8))
    require(magic == b"PAR1" and 0 < length < end - 8, "invalid Parquet footer")
    data = os.pread(handle.fileno(), length + 8, end - length - 8)
    return pq.read_metadata(io.BytesIO(b"PAR1" + data)), hashlib.sha256(data).hexdigest()


def groups(meta, row):
    start, stop = row["start"], row["stop"]
    require(meta.num_rows == row["n"], "invalid parquet length")
    offset = 0
    for j in range(meta.num_row_groups):
        rg = meta.row_group(j)
        end = offset + rg.num_rows
        if offset < stop and end > start:
            lo, hi = max(start, offset), min(stop, end)
            check_slice(start, stop, lo, hi)
            yield rg, offset, lo, hi
        offset = end


def plain(rg, key):
    col = next(rg.column(i) for i in range(rg.num_columns) if rg.column(i).path_in_schema == key)
    require(col.compression == "UNCOMPRESSED" and col.encodings == ("RLE", "PLAIN")
            and not col.has_dictionary_page and col.total_uncompressed_size == col.total_compressed_size,
            "not the original PLAIN archive")
    return col


def read_numbers(handle, meta, row):
    """Read only authorized values of the documented single-page PLAIN chunks.

    Numeric arrays are fixed-width contiguous values following definition and
    repetition levels. HDF5 and NPZ slices independently cross-check every row.
    """
    keys = {"frame_index": ("<i8", 1), "episode_index": ("<i8", 1), "index": ("<i8", 1),
            "timestamp": ("<f4", 1), "source_timestamp": ("<f8", 1),
            "observation.state.list.element": ("<f4", 8), "action.list.element": ("<f4", 8),
            "observation.pose.list.element": ("<f4", 6),
            "observation.gripper_state_raw": ("<f4", 1)}
    fields = {key: [] for key in keys}
    for rg, begin, lo, hi in groups(meta, row):
        for key, (dtype, d) in keys.items():
            col = plain(rg, key)
            width = d * np.dtype(dtype).itemsize
            require(col.num_values == d * rg.num_rows and (col.statistics is None or col.statistics.null_count == 0)
                    and 0 < col.total_compressed_size - width * rg.num_rows < 400, "invalid plain values")
            addr = col.data_page_offset + col.total_compressed_size - width * (begin + rg.num_rows - lo)
            data = os.pread(handle.fileno(), (hi - lo) * width, addr)
            arr = np.frombuffer(data, dtype=dtype).reshape(hi - lo, d)
            fields[key].append(arr[:, 0] if d == 1 else arr)
    return {k.replace("observation.", "").replace(".list.element", ""): np.concatenate(v)
            for k, v in fields.items()}


def verify_jpegs(handle, rg, begin, lo, hi, key, buffers):
    """Byte-for-byte check using HDF5 lengths, without touching outside JPEGs."""
    col = plain(rg, "observation.images." + key + ".bytes")
    require(col.num_values == rg.num_rows and len(buffers) == hi - lo, "bad image count")
    size = col.total_compressed_size
    payload = b"".join(struct.pack("<I", len(buf)) + buf for buf in buffers)
    require(len(payload) < size, "wrong image lengths")
    if lo > begin:
        # Leading boundary group. The permitted suffix finishes at page end.
        require(hi == begin + rg.num_rows, "segment shorter than row group")
        start = size - len(payload)
    else:
        # Uncompressed DataPage V1. Validate header/levels, then read just
        # the authorized prefix (or all rows of an interior group).
        fd = handle.fileno()
        head = os.pread(fd, 32, col.data_page_offset)
        require(head[:3] == b"\x15\x00\x15", "unexpected parquet page")
        length = 0
        for i, octet in enumerate(head[3:10]):
            length |= (octet & 127) << (7 * i)
            if octet < 128:
                break
        header = size - (length >> 1)
        require(10 <= header < 32 and length % 2 == 0, "expected a single image page")
        levels = struct.unpack("<I", os.pread(fd, 4, col.data_page_offset + header))[0]
        start = header + 4 + levels
        require(1 <= levels <= 8 and start + len(payload) <= size, "bad image page levels")
        if hi == begin + rg.num_rows:
            require(start + len(payload) == size, "image count mismatch")
    actual = os.pread(handle.fileno(), len(payload), col.data_page_offset + start)
    require(payload == actual, f"Parquet/HDF5 JPEG mismatch at {key} {lo}:{hi}")


def npy_slice(z, name, lo, hi):
    with z.open(name + ".npy") as f:
        require(np.lib.format.read_magic(f) == (1, 0), "unexpected NPY version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        require(not fortran and not dtype.hasobject and 0 <= lo < hi <= shape[0], "invalid NPY slice")
        stride = int(np.prod(shape[1:])) * dtype.itemsize
        f.seek(lo * stride, 1)
        return np.frombuffer(f.read((hi - lo) * stride), dtype=dtype).reshape((hi - lo, *shape[1:]))


def check_cache_and_bank(archive, row, numbers):
    ep, lo, hi = row["episode"], row["start"], row["stop"]
    record = archive.records[ep]
    with ZipFile(row["cache"]) as z:
        require({v.filename: [v.CRC, v.file_size] for v in z.infolist()} == record["archive"],
                "cache central directory mismatch")
        for k in ("timestamp", "state", "pose", "action"):
            np.testing.assert_array_equal(npy_slice(z, k, lo, hi), numbers[k])
        np.testing.assert_array_equal(npy_slice(z, "grip", lo, hi), numbers["gripper_state_raw"])
        require(np.all(npy_slice(z, "valid", lo, hi) == 1), "invalid measurements")
        cache_method = [z.getinfo(k + ".npy").compress_type for k in ("cams", "tactile")]
    feat = archive.bank / "features"
    receipt = json.loads(load(feat / (ep + ".json")))
    require(receipt["sha256"] == archive.features["files"][ep], "bank receipt mismatch")
    times = np.array(grid(lo, hi), dtype="i8")
    start = sum(len(grid(a, b)) for a, b in zip(record["bounds"][:2], record["bounds"][1:3]))
    end = start + len(times)
    with ZipFile(feat / (ep + ".npz")) as z:
        ids = npy_slice(z, "ids", start, end)
        np.testing.assert_array_equal(ids, np.column_stack([np.full_like(times, 2), times]))
        t = times - lo
        state, action = numbers["state"], numbers["action"]
        cond = np.concatenate([state[t]] + [state[t] - state[t - lag] for lag in (1, 4, 8)], axis=1)
        for k, expected in (("anchor", action[t]), ("condition", cond),
                            ("target", action[t[:, None] + np.arange(1, 17)])):
            np.testing.assert_array_equal(npy_slice(z, k, start, end), expected)
        for key, shape in (("video", (64, 1024)), ("touch", (16, 512))):
            with z.open(key + ".npy") as f:
                require(np.lib.format.read_magic(f) == (1, 0), "invalid feature header")
                size, order, dtype = np.lib.format.read_array_header_1_0(f)
                require(size == (receipt["windows"], *shape) and dtype == np.float16 and not order,
                        "unexpected feature format")
    return dict(cache_method=cache_method, archived_bank_sha256=receipt["sha256"],
                bank_first_row=start, bank_stop_row=end)
