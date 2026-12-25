"""Pinned train/validation catalogue and read-only Recog 07 episode operations."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import recog07_freeze_common as common
from openvitac_fm import ROOT, digest
from recog07_freeze_common import TASK, require
from tacmind_features import (CAMERAS, TACTILE, TacMindDataset, camera_image, check_catalog,
                              tactile_image)
from tacmind_rollout import checksum as sha, read
from tacloop.datasets.tacmind import _h264_rows

VERIFIED = "9c6679880b526836c9dc664ad2cea9d24dad810b8bfe0ce7bc02c92dbe0a6387"
LEGACY = "1126cf9d41b5dcd29b2db87e619215c1c84d035a0e01b9b6438f763f2e40990e"
SPLIT = "384229da40904e6cd08b8b94a522a74c64c9c613fd8f99d36467085d8b7483ae"
NTRAIN, NVAL = 20933, 2318
PROBE = 1201007
TICKS = (0, 4, 52)


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


@contextmanager
def atomic(path, *, replace=False):
    """Flush data, then publish in one directory operation. Receipts never replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name+".", delete=False)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(f.name, path)
        else:
            os.link(f.name, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(f.name).unlink(missing_ok=True)


def publish(path, data, *, replace=False):
    with atomic(path, replace=replace) as f:
        f.write((json.dumps(data, sort_keys=True, allow_nan=False, indent=2)+"\n").encode())


def catalog(root):
    """Resolve name -> file only from the two pinned manifests. No directory walk."""
    folder = Path(root)/"hdf5"/TASK
    require(sha(folder/"verified.json") == VERIFIED, "different Recog 07 verification")
    v = check_catalog(Path(root), TASK)
    col = read(folder/"collection.json")
    rows = {f"{TASK}/{r['seed']}": r for r in col["episodes"]}
    s = v["split"]
    names = s["train"] + s["val"]
    require(v["split_sha256"] == SPLIT and list(map(len, (s["train"], s["val"], s["test"]))) == [80,10,10]
            and len(rows) == len(col["episodes"]) == 100 and set(names+s["test"]) == set(rows)
            and not set(common.SCENES).intersection(r["seed"] for r in rows.values())
            and col["suite"] == "tac_recog" and col["task_id"] == 7 and col["task_name"] == v["task_name"]
            and v["spec"]["camera_names"] == list(CAMERAS+TACTILE), "split or sensor identity")
    allowed = []
    for i, name in enumerate(names):
        r = rows[name]
        require(r["file"] == f"episodes/recog7_seed{r['seed']}.hdf5", "unsafe recording path")
        allowed.append(dict(r, name=name, ordinal=i, split="train" if i < 80 else "val",
                            count=r["frames"]-15))
    require([sum(r["count"] for r in part) for part in (allowed[:80], allowed[80:])] == [NTRAIN,NVAL],
            "window count changed")
    return v, allowed


def legacy(root, rows):
    old = Path(root)/"cache_v1"/TASK
    require(sha(old/"complete.json") == LEGACY, "different original feature bank")
    spec = read(old/"complete.json")
    require(spec["names"] == [r["name"] for r in rows] and spec["ntrain"] == 80
            and spec["catalog"] == VERIFIED and spec["split_sha256"] == SPLIT
            and spec["offsets"] == list(common.OFFSETS["R4"]) and spec["history"] == 32
            and spec["horizon"] == 16 and spec["action_offset"] == 0
            and sha(ROOT/"scripts/tacmind_features.py") == spec["source"]
            and all(sha(ROOT/k) == h for k,h in spec["encoding"].items())
            and sha(old/"sensor.npz") == spec["files"]["sensor.npz"], "old source or calibration mismatch")
    return spec


def find_row(rows, episode, t):
    require(isinstance(t, (int, np.integer)) and not isinstance(t, bool), "invalid t")
    for row in rows:
        if str(episode) in (row["name"], str(row["seed"])):
            require(0 <= t < row["count"], "not a complete command window")
            return row
    raise ValueError("episode outside train/validation whitelist")


@contextmanager
def recording(root, row):
    """Use a one-file dataset. Even test headers must stay unopened."""
    v, rows = catalog(root)
    require(find_row(rows, row["name"], 0) == row, "record not in frozen manifest")
    path = Path(root)/"hdf5"/TASK/row["file"]
    require(not path.is_symlink() and path.stat().st_size == row["bytes"]
            and sha(path) == row["sha256"], "changed recording "+row["name"])
    splits = {k: [row["name"]] if k == row["split"] else [] for k in v["split"]}
    ds = TacMindDataset(path, split=row["split"], cam_size=None, splits=splits)
    with ds.open_episode(row["name"]) as ep:
        d = ep.demo
        meta = json.loads(d.parent.attrs["env_args"])
        joint, spec = meta["joint_action"], v["spec"]
        require(d.attrs["success"] and int(d.attrs["seed"]) == row["seed"]
                and ep.dt == .05 and meta["physics_dt"] == .01 and joint["observations"] == "pre-action"
                and all(joint[k] == spec[k] for k in ("arm_scale","arm_offset","state_names","arm_joint_names"))
                and len(d["actions"]) == row["frames"], "invalid pre-action contract")
        for key,shape in zip(CAMERAS+TACTILE, spec["vision_shapes"]+[spec["image_shape"]]*2):
            a = d["obs"][key].attrs
            require(a["lossless"] and a["format"] == "tacmind.rgb.lossless-h264"
                    and a["num_frames"] == row["frames"] and list(a["frame_shape"]) == shape,
                    "recorded image format")
        yield ep


def labels(ep):
    n = len(ep.demo["actions"])
    q = common.condition(ep.proprio(slice(0, n-15)))
    u = ep.action(slice(0, n))
    y = u[np.arange(len(q))[:, None] + np.arange(16)]
    require(y.shape == (len(q),16,8) and np.isfinite(y).all(), "invalid command")
    return q, y


def sensors(ep, keys, start, stop):
    require(keys in (CAMERAS, TACTILE), "unknown sensors")
    transform = camera_image if keys == CAMERAS else tactile_image
    return np.stack([np.stack([transform(x) for x in _h264_rows(ep.demo["obs"][key], slice(start, stop))])
                     for key in keys], axis=1)


def read_observation(root, window, episode, t):
    """Unbatched native preprocessed packet, sampled directly from the recording."""
    row = find_row(catalog(root)[1], episode, t)
    fi, ti = common.frames(t, window), common.history(t)
    with recording(root, row) as ep:
        rgb = sensors(ep, CAMERAS, int(fi[0]), t+1)
        touch = sensors(ep, TACTILE, int(ti[0]), t+1)
        q = common.condition(ep.proprio(slice(t,t+1)))[0]
        return dict(state=q, rgb=rgb[fi-fi[0]], touch=touch[ti-ti[0]])


def native_arrays(root, spec, row, q, y):
    """Read only native feature members and compare the complete original labels."""
    path = Path(root)/"cache_v1"/TASK/f"{row['seed']}.npz"
    require(sha(path) == spec["files"][path.name], "legacy episode hash "+row["name"])
    with np.load(path, allow_pickle=False) as old:
        c = old["cond"]
        require(c.shape == (row["count"],36) and np.array_equal(c[:,:9], q)
                and np.array_equal(old["y"], y), "legacy q_t or command mismatch")
        return old["full"], old["touch"]


def check_arrays(row, q, y, video, touch):
    n = row["count"]
    require(q.shape == (n,9) and y.shape == (n,16,8) and q.dtype == y.dtype == np.float32
            and video.shape == (n,64,1024) and touch.shape == (n,16,512)
            and video.dtype == touch.dtype == np.float16
            and all(np.isfinite(x).all() for x in (q,y,video,touch)), "invalid frozen array")
    # The tokenizer pads the AE channels before adding disjoint time/finger channels.
    for finger in np.split(touch[...,:64], 2, axis=1):
        require(finger.astype(np.float32).var() > 0, "empty continuous tactile content")
