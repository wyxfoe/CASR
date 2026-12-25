"""Sealed Recog 07 input and receipt format shared by the CPU and offline GPU tools."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager

import numpy as np

TASK, MODE = "recog/07", "query"
TICKS = (0, 31, 63)
CONFIGS = {"R4": (4, 2), "L4": (4, 10), "L16": (16, 2), "D32": (32, 1)}
BASE = "d762fa1402af68149d91988470d711337334e54f"
CHECKPOINT = "8aee23f2339a8bbfa4e291fc807849d858fe77afae8100e17fe054c43caabdd9"
COMPLETED = "6b9ffab36aee9853b6f9112dc961d3db6a8f2d08d259041dc72158d3ba5af81b"
KEYS = "dd5d01fe489777291c37c3080eb43d86062f4d32ab03b6302e4229b64fdb94e1"
MATRIX = "5ab33bb5ffecb04f80072a313f4ee3819eed5d2fb995f34ceeae798282d7a8b3"
PACK_FILES = {"train.npz", "val.npz", "input_manifest.csv", "benchmark_keys.csv",
              "configs.json", "provenance.json", "train_sources.csv"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as fp:
        h = hashlib.sha256()
        for block in iter(lambda: fp.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as fp:
        return list(csv.DictReader(fp))


@contextmanager
def atomic(path):
    """Same-filesystem, durable file content, publish once without clobbering."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial.", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        yield pending
        with pending.open("rb") as fp:
            os.fsync(fp.fileno())
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def dump(path, data):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def table(path, data, fields=None):
    with atomic(path) as tmp, tmp.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields or list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def seal(folder, names, **extra):
    dump(folder/"complete.json", dict(**extra, sha256={n: sha(folder/n) for n in sorted(names)}))


def verify(folder, names):
    stamp = read(folder/"complete.json")
    require(set(stamp["sha256"]) == set(names), f"incomplete file set: {folder}")
    for n in names:
        require(sha(folder/n) == stamp["sha256"][n], f"wrong SHA256: {folder/n}")
    return stamp


def offsets(config):
    n, d = CONFIGS[config]
    return list(range(-(n-1)*d, 1, d))


def matrix(path):
    active = {k: v for k, v in read(path).items() if v["gpu"]}
    require(list(active) == list(CONFIGS), "unexpected GPU schedule")
    for k, (n, d) in CONFIGS.items():
        cfg = active[k]
        require((cfg["T"], cfg["d"], cfg["offsets"], cfg["group"], cfg["recog"])
                == (n, d, offsets(k), n//2, True), f"unexpected sampling contract: {k}")
    require(sha(path) == MATRIX, "unfrozen configs")
    return active


def check_keys(path, selected):
    expected = []
    for source in selected[:5]:
        grid = range(32, source["frames"] - 15, 4)
        require(len(grid) >= 4, "short recording")
        for percent in (20, 40, 60, 80):
            index = ((len(grid)-1)*percent + 50)//100
            expected.append(dict(episode=f"{TASK}/{source['seed']}", frames=str(source["frames"]),
                                 percent=str(percent), t=str(grid[index])))
    require(rows(path) == expected and sha(path) == KEYS, "benchmark keys differ from fixed grid")
    return expected


def schedule(round_id, config):
    require(1 <= round_id <= 4 and config in CONFIGS, "unknown measurement batch")
    return (list(CONFIGS).index(config) - (round_id-1)) % 4 + 1


def packet(arrays, index, config):
    """Materialize a contiguous host packet before timing. Validation is already native R4."""
    rgb = arrays["rgb"][index]
    if len(rgb) == 32:
        rgb = rgb[np.asarray(offsets(config)) + 31]
    else:
        require(config == "R4" and len(rgb) == 4, "validation is native only")
    return dict(state=arrays["state"][index], rgb=rgb, touch=arrays["touch"][index])


def packet_hashes(p):
    return {k+"_sha256": tensor_sha(v) for k, v in p.items()}


def load_pack(folder, stage, config):
    stamp = verify(folder, PACK_FILES)
    matrix(folder/"configs.json")
    require(sha(folder/"benchmark_keys.csv") == KEYS, "unexpected benchmark grid")
    validation = stage == "check"
    part = "val" if validation else "train"
    count, n = (3, 4) if validation else (20, 32)
    manifest = [r for r in rows(folder/"input_manifest.csv")
                if r["split"] == part and r["config"] == config]
    require(len(manifest) == count, "missing inputs")
    with np.load(folder/(part+".npz"), allow_pickle=False) as f:
        require(set(f.files) == {"state", "rgb", "touch"}, "unexpected archive members")
        a = {k: f[k] for k in f}
    for k, shape, dtype in [("state", (count,9,9), "f4"), ("rgb", (count,n,2,256,256,3), "u1"),
                             ("touch", (count,32,2,28,16), "u1")]:
        require(a[k].shape == shape and a[k].dtype == np.dtype(dtype), f"bad {k}")
    keys = rows(folder/"benchmark_keys.csv")
    requests = []
    for i, r in enumerate(manifest):
        e, t = int(r["episode"].split("/")[-1]), int(r["t"])
        expected = (f"{TASK}/1201007", TICKS[i]) if validation else (keys[i]["episode"], int(keys[i]["t"]))
        require((r["episode"], t) == expected and int(r["index"]) == i, "wrong sample sequence")
        p = packet(a, i, config)
        require(all(r[k] == h for k, h in packet_hashes(p).items()), "packet contents mismatch")
        requests.append((e, t, p, r))
    return stamp, requests
