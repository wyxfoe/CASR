"""Lossless native observations and immutable files, shared by static and live Recog 07."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from recog07_freeze_common import SCENES, TASK, require
from tacmind_rollout import CAMERAS, PADS, checksum, selected

SENSORS = CAMERAS + PADS
SHAPES = {k: (448, 448, 3) if k in CAMERAS else (240, 320, 3) for k in SENSORS}
FRAME_BYTES = sum(int(np.prod(x)) for x in SHAPES.values())
MAX_STEPS = 552
VAL = 1201007
TICKS = (0, 4, 52)
VERIFIED = "9c6679880b526836c9dc664ad2cea9d24dad810b8bfe0ce7bc02c92dbe0a6387"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="microseconds")


def sha_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def as_json(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(type(x))


def encoded(data):
    return json.dumps(data, default=as_json, allow_nan=False, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False).encode() + b"\n"


def sync_dir(folder):
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def atomic_file(path):
    """A completed inode is linked exactly once. Existing evidence is never replaced."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, path)
        finally:
            os.unlink(temp.name)
            sync_dir(path.parent)


def publish(path, data):
    with atomic_file(path) as stream:
        stream.write(encoded(data))


def hashes(folder):
    result = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink(), "unexpected symlink in evidence")
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = checksum(path)
    return result


def check_catalog(root):
    folder = root / "hdf5" / TASK
    require(checksum(folder / "verified.json") == VERIFIED, "wrong Recog 07 data manifest")
    return selected(folder, TASK)


def validation_rows(root):
    """Read one allowlisted recording only. Never enumerate an episodes directory."""
    from tacloop.datasets.tacmind import TacMindDataset, _h264_rows

    item = check_catalog(root)[-1]
    require(item["seed"] == VAL, "wrong validation seed")
    path = root / "hdf5" / TASK / item["file"]
    require(not path.is_symlink() and checksum(path) == item["sha256"], "changed validation data")
    name = f"{TASK}/{VAL}"
    dataset = TacMindDataset(path, cam_size=None, split="val", splits=dict(train=[], val=[name], test=[]))
    with dataset.open_episode(name) as ep:
        span = slice(0, TICKS[-1] + 1)
        q = ep.proprio(span)
        y = ep.action(slice(0, TICKS[-1] + 16))
        pixels = {k: _h264_rows(ep.demo["obs"][k], span) for k in SENSORS}
    for key in SENSORS:
        require(pixels[key].dtype == np.uint8 and pixels[key].shape == (span.stop, *SHAPES[key]),
                f"invalid validation stream {key}")
    return q, y, pixels


def pixel_row(streams, t):
    return {name: streams[name][t] for name in SENSORS}


def observation(q, images):
    """Reconstruct the upstream pre-action observation for a static CPU check."""
    import torch
    return {"observation.state": torch.from_numpy(q),
            **{"observation.images." + k: torch.from_numpy(v) for k, v in images.items()}}


class RawWriter:
    """Append RGB bytes at each control boundary. No video codec or extra render."""
    def __init__(self, folder):
        self.path = folder / "raw"
        self.path.mkdir()
        self.frames = []
        self.stack = ExitStack()
        try:
            self.files = {k: self.stack.enter_context((self.path / (k + ".rgb")).open("xb"))
                          for k in SENSORS}
        except BaseException:
            self.stack.close()
            raise

    def append(self, t, sim_step, images):
        require(t == len(self.frames) and set(images) == set(SENSORS), "missing raw observation")
        for k, x in images.items():
            require(x.dtype == np.uint8 and x.shape == SHAPES[k], f"invalid {k} image")
        row = dict(t=t, sim_step=sim_step, time_s=t * .05, sha256={})
        for k, stream in self.files.items():
            x = np.ascontiguousarray(images[k])
            require(stream.write(x) == x.nbytes, f"short write for {k}")
            row["sha256"][k] = sha_array(x)
        self.frames.append(row)

    def close(self):
        try:
            for stream in self.files.values():
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            self.stack.close()
        sync_dir(self.path)

    def index(self, seed, steps):
        return [dict(row, scene_seed=seed, request_t=i // 4 * 4 if i < steps else None)
                for i, row in enumerate(self.frames)]


def raw_arrays(folder, n):
    arrays = {}
    for k, shape in SHAPES.items():
        path = folder / "raw" / (k + ".rgb")
        require(not path.is_symlink() and path.stat().st_size == n * int(np.prod(shape)),
                f"bad raw byte count for {k}")
        arrays[k] = np.memmap(path, mode="r", dtype=np.uint8, shape=(n, *shape))
    return arrays


def check_frames(folder, index, seed, steps, first_counter):
    require(seed in (*SCENES, VAL) and len(index) == steps + 1, "incorrect boundary count")
    arrays = raw_arrays(folder, steps + 1)
    for t, row in enumerate(index):
        require(row["scene_seed"] == seed and row["t"] == t and row["time_s"] == t * .05
                and row["sim_step"] == first_counter + t
                and row["request_t"] == (t // 4 * 4 if t < steps else None), "frame clock mismatch")
        require(row["sha256"] == {k: sha_array(x[t]) for k, x in arrays.items()},
                f"incorrect RGB content at {t}")
    return arrays
