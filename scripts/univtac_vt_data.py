"""UniVTAC clean51 VT baseline sensor, label and cache contract. No simulator or model imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from tacmind_rollout import checksum, read, require
from univtac_data import CAMERAS, TACTILE, TASK, DATA, H, EXEC, protocol, decode

ARMS = ("act", "diffusion")
SOURCES = tuple([f"observation/{k}/rgb" for k in CAMERAS] +
                [f"tactile/{k}/rgb_marker" for k in TACTILE])
SHAPES = ((270, 480, 3),) * 2 + ((240, 320, 3),) * 2
NTRAIN, NVAL = 515, 65
SPLIT = "161d06fe1c802318d49947f12b8868094c1838c49c0e01bc6b1de097119afd6d"
ORDER = "9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf"
VAL_REF = "327df2f7c6b12a049fdd90a1e127a0a7a842822ab1067c723d9690eba00d7432"
RECIPE = dict(observations=list(SOURCES), image_order=["front", "wrist", "left", "right"],
              raw_shapes=[list(s) for s in SHAPES], dtype="uint8", resize="cv2.INTER_AREA 256x256",
              color="RGB unchanged at OpenCV stream decode, no BGR swap",
              state="seven arm rad and first finger m / .04, no clamp",
              labels="q[t+1:t+17], identical units to state", hz=60, physics_hz=120,
              history={"act": [0], "diffusion": [-1, 0]}, prefix_start={"act": 0, "diffusion": 1},
              first_frame="repeat previous observation at t=0, mask DP past action",
              prefix=EXEC, horizon=H, noise="train_rgb_baseline.sample_seed(grasp_classify,scene,t)")


def save(path, row):
    with path.open("x") as f:
        json.dump(row, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
        f.write("\n")


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def resize(sources):
    """Training streams and online observations use this same conversion, including both markers."""
    import cv2
    require(len(sources) == 4 and all(
        x.dtype == np.uint8 and x.shape == shape for x, shape in zip(sources, SHAPES)),
        "invalid head, wrist, left or right rgb_marker")
    return np.stack([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA) for x in sources])


def scale(raw):
    require(raw.shape[-1] == 8 and np.isfinite(raw).all(), "invalid proprioception")
    state = raw.astype(np.float32, copy=True)
    state[..., 7] /= .04
    return state


def physical(y):
    require(y.shape[-2:] == (H, 8) and y.dtype == np.float32 and np.isfinite(y).all(), "bad output")
    u = y.copy()
    u[..., 7] *= .04
    return u


def start(arm):
    require(arm in ARMS, "unknown VT policy")
    return RECIPE["prefix_start"][arm]


def executed(y, arm):
    first = start(arm)
    return y[..., first:first + EXEC, :]


def labels(q):
    """Return complete future windows in natural episode order, plus all train moment pairs."""
    require(q.ndim == 2 and q.shape[1] == 9 and len(q) > H and np.isfinite(q).all(), "bad joint stream")
    raw = q[:, :8].astype(np.float32, copy=True)
    t = np.arange(len(q) - H)
    x = scale(raw)
    return dict(raw=raw[t], state=x[t], target=x[t[:, None] + 1 + np.arange(H)],
                prev=np.maximum(t - 1, 0), x=x[:-1], y=x[1:])


def episode(path, row):
    import h5py
    require(checksum(path) == row["sha256"], "wrong UniVTAC payload")
    with h5py.File(path, "r") as f:
        q, steps = f["embodiment/joint"][:], f["step"][:]
        arrays = labels(q)
        n = len(arrays["raw"])
        require(steps.shape == (len(q),) and (np.diff(steps) == 2).all()
                and all(len(f[k]) == len(q) for k in SOURCES), "unsynchronized observations")
        streams = [f[k][:n] for k in SOURCES]
        arrays["images"] = np.stack([resize([decode(frame) for frame in frames])
                                     for frames in zip(*streams)])
    arrays["physical"] = steps[:n].copy()
    arrays["ids"] = np.column_stack((np.full(n, row["seed"], dtype="i8"), np.arange(n)))
    return arrays


def prepare(root, out):
    """Only the 16+2 names pinned by the native clean51 SHA are opened."""
    import cv2
    cv2.setNumThreads(1)
    split = protocol(root)
    require(fingerprint(split) == SPLIT and split["version"] == DATA, "changed native split")
    ref = root / "unidev01/policy" / TASK / "vision_s0"
    require(read(ref / "completed.json")["order"] == ORDER and
            checksum(ref / "val.npz") == VAL_REF, "different FM reference")
    out.mkdir(parents=True, exist_ok=False)
    images = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8,
                                       shape=(NTRAIN + NVAL, 4, 256, 256, 3))
    items, files, at = [], {}, 0
    for part in ("train", "val"):
        for name in split[part]:
            row = split["files"][name]
            a = episode(root / "data" / row["file"], row)
            im = a.pop("images")
            n = len(im)
            images[at:at+n] = im
            a["prev"] += at
            # Thumbnail of the actual distributions, without any class or target metadata.
            std = np.stack([im[:, k].std(dtype=np.float64) for k in range(4)])
            require((std > 1).all() and not np.array_equal(im[:, 2], im[:, 3]), "blank or duplicated streams")
            files[name] = dict(split=part, start=at, windows=n, frames=n+H,
                               first_pts=int(a["physical"][0]), image_std=std.tolist(),
                               channel_mean=im.mean(axis=(0, 2, 3)).tolist(),
                               range_u8=[[int(im[:, k].min()), int(im[:, k].max())] for k in range(4)])
            items.append(a)
            at += n
        require(at == (NTRAIN if part == "train" else NTRAIN + NVAL), "unexpected number of windows")
    images.flush()
    del images
    arr = {k: np.concatenate([row[k] for row in items])
           for k in ("ids", "state", "target", "raw", "prev", "physical")}
    for k in ("x", "y"):
        arr[k + "train"] = np.concatenate([row[k] for row in items[:len(split["train"])]])
    with np.load(ref / "val.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], arr["ids"][NTRAIN:])
        np.testing.assert_array_equal(z["target"], arr["target"][NTRAIN:])
    with (out / "frames.npz").open("xb") as f:
        np.savez(f, **arr)
    meta = dict(task=TASK, split=split, split_sha256=SPLIT, val_reference_sha256=VAL_REF,
                order_sha256=ORDER, train=NTRAIN, val=NVAL, frames=files, recipe=RECIPE,
                statistics_frames=len(arr["xtrain"]), opencv=cv2.__version__, numpy=np.__version__,
                implementation=checksum(__file__),
                files={k: checksum(out / k) for k in ("images.npy", "frames.npz")})
    save(out / "manifest.json", meta)
    print("PREPARED", TASK, NTRAIN, NVAL, meta["statistics_frames"], checksum(out / "manifest.json"))


def cached(folder):
    meta = read(folder / "manifest.json")
    require(meta["task"] == TASK and meta["recipe"] == RECIPE and meta["implementation"] == checksum(__file__)
            and meta["train"] == NTRAIN and meta["val"] == NVAL and meta["order_sha256"] == ORDER
            and meta["split_sha256"] == fingerprint(meta["split"]) == SPLIT
            and meta["val_reference_sha256"] == VAL_REF
            and meta["files"] == {k: checksum(folder / k) for k in ("frames.npz", "images.npy")},
            "unverified UniVTAC VT cache")
    with np.load(folder / "frames.npz", allow_pickle=False) as z:
        a = dict(z)
    a["images"] = np.load(folder / "images.npy", mmap_mode="c", allow_pickle=False)
    n = NTRAIN + NVAL
    require(a["images"].shape == (n, 4, 256, 256, 3) and a["images"].dtype == np.uint8
            and a["target"].shape == (n, H, 8) and a["raw"].shape == a["state"].shape == (n, 8)
            and a["xtrain"].shape == a["ytrain"].shape == (NTRAIN + (H-1)*16, 8)
            and a["physical"].shape == (n,), "cache layout")
    np.testing.assert_array_equal(a["state"], scale(a["raw"]))
    pos = off = 0
    for part in ("train", "val"):
        for name in meta["split"][part]:
            f = meta["frames"][name]
            count = f["windows"]
            ix = slice(pos, pos + count)
            t = np.arange(count)
            seed = meta["split"]["files"][name]["seed"]
            require(f["split"] == part and f["start"] == pos, "broken episode layout")
            np.testing.assert_array_equal(a["ids"][ix], np.column_stack((np.full(count, seed), t)))
            np.testing.assert_array_equal(a["prev"][ix], pos + np.maximum(0, t - 1))
            np.testing.assert_array_equal(a["physical"][ix], f["first_pts"] + 2*t)
            np.testing.assert_array_equal(a["target"][ix][:-1, 0], a["state"][ix][1:])
            if part == "train":
                window = off + t[:, None] + np.arange(H)
                np.testing.assert_array_equal(a["xtrain"][off + t], a["state"][ix])
                np.testing.assert_array_equal(a["ytrain"][window], a["target"][ix])
                np.testing.assert_array_equal(a["xtrain"][off+1:off+count+H-1],
                                              a["ytrain"][off:off+count+H-2])
                off += count + H - 1
            pos += count
        require(pos == (NTRAIN if part == "train" else n), "wrong cohort size")
    return a, meta


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.out)
    cached(args.out)
