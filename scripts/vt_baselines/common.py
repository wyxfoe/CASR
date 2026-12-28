"""Data contract for native four-image ACT and DP. Never import a simulator here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

KEYS = tuple(f"observation.images.{k}" for k in ("front", "wrist", "left", "right"))
ARMS = ("act", "diffusion")
UNI = "grasp_classify"
FR3 = ("cap", "draw", "dispense", "gauze")
H, BATCH, STEPS = 16, 128, 8000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for buf in iter(lambda: fp.read(4 << 20), b""):
            digest.update(buf)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    line = json.dumps(value, indent=2, allow_nan=False)
    with Path(path).open("x") as fp:
        fp.write(line + "\n")


def statistics(x, y):
    """Call with training rows only. Same convention as train_rgb_baseline.py."""
    def moments(rows):
        a = (rows if isinstance(rows, np.ndarray) else np.concatenate(rows)).astype("d")
        check(a.ndim == 2 and a.shape[1] == 8 and len(a) and np.isfinite(a).all(),
              "expected finite, nonempty training rows (N,8)")
        return dict(mean=a.mean(0).astype("f"), std=np.maximum(a.std(0), 1e-6).astype("f"))

    stats = {"observation.state": moments(x), "action": moments(y)}
    for key in KEYS:
        stats[key] = dict(mean=np.asarray([.485, .456, .406], "f")[:, None, None],
                          std=np.asarray([.229, .224, .225], "f")[:, None, None])
    return stats


def observation(state, images):
    """Images are in front, wrist, left, right order. The online worker uses this same path."""
    check(state.dtype == torch.float32 and state.shape[1:] in ((8,), (2, 8)), "state or history width")
    if isinstance(images, torch.Tensor):
        check(images.ndim == state.ndim + 3, "image rank")
        images = images.unbind(-4)
    result = {"observation.state": state}
    for name, view in zip(KEYS, images, strict=True):
        check(view.device == state.device and view.dtype == torch.uint8 and
              view.shape == (*state.shape[:-1], 256, 256, 3), f"invalid {name}")
        result[name] = view.movedim(-1, -3).float().div_(255)
    return result


def fit(*, bank, batch, validate, out, task, arm, seed, phase):
    from .training import run
    return run(bank, batch, validate, Path(out), task, arm, seed, phase)
