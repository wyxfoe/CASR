"""The same native RGB24 sensor contract for HDF5 decoding and worker requests."""
from __future__ import annotations

import hashlib

import numpy as np

TASK = "recog07"
NATIVE_TASK = "recog/07"
METHOD = "diffusion"
SENSORS = ("agentview", "wristview", "gsmini_left", "gsmini_right")
RAW = ((448, 448, 3), (448, 448, 3), (240, 320, 3), (240, 320, 3))
EDGE = 256
H, PREFIX, BATCH, STEPS = 16, 4, 128, 8000
NTRAIN, NVAL = 20933, 2318
PROBE = 1201007
TICKS = (0, 4)
# Native CUDA sampler receipts, policy/caps01 and caps12, independent of model RNG.
ORDERS = (
    "90539fcd0ea4b08de7062087e5e5f21a3a1e3aceea12f37cfb16b8396dba3627",
    "8cd09dcb0954ab61d833b259b2599c78889fadb2b5699f30789aff031104b36d",
    "ca4bf840977bcfb5c4cd61f8e06732510f7e524184901095083c032cc649acd3",
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sample_seed(scene, t):
    """scene is a scene seed (or a validation recording ID), t a control index."""
    key = f"0/{NATIVE_TASK}/{scene}/{t}/rgb_dev".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def resize(key, frames):
    import cv2
    shape = RAW[SENSORS.index(key)]
    check(frames.ndim == 4 and frames.shape[1:] == shape and frames.dtype == np.uint8,
          f"expected native uint8 RGB frames for {key}")
    return np.stack([cv2.resize(frame, (EDGE, EDGE), interpolation=cv2.INTER_AREA)
                     for frame in frames])


def pixels(images):
    check(set(images) == set(SENSORS), "expected both cameras and both GSmini pads")
    return np.stack([resize(key, images[key]) for key in SENSORS], axis=1)


def indices(length):
    """Keep the native window count. Only the missing past command is masked."""
    check(length >= H, "episode too short")
    t = np.arange(length - H + 1, dtype=np.int64)
    previous = np.maximum(t - 1, 0)
    return t, previous, t[:, None] + np.arange(H)
