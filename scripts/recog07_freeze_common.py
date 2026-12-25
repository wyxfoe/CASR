"""One causal Recog 07 sensor and S3 contract for materialization and deployment.

Imports are intentionally light so the official simulator can pack inputs without
importing the training code or initializing an accelerator.
"""
from __future__ import annotations

import numpy as np

PROJECT = "recog07_s3_r4_l16_freeze_20261227"
TASK = "recog/07"
WINDOWS = ("R4", "L16")
OFFSETS = {"R4": (-6, -4, -2, 0), "L16": tuple(range(-30, 1, 2))}
MODES = ("vision", "parallel", "query")
SCENES = tuple(range(9000, 9005))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _index(t, offsets):
    i = np.asarray(t)
    require(i.dtype.kind in "ui" and (i >= 0).all(), "expected nonnegative control indices")
    return np.maximum(i.astype(np.int64)[..., None] + offsets, 0)


def frames(t, window):
    require(window in WINDOWS, "invalid visual window")
    return _index(t, OFFSETS[window])


def history(t):
    return _index(t, np.arange(-31, 1))


def condition(state):
    require(state.ndim == 2 and state.shape[1] == 9 and state.dtype == np.float32
            and np.isfinite(state).all(), "expected [N,9] finite FP32 proprioception")
    return state


def pack_history(history, window):
    """The last row is q_t and the observation preceding command a_t."""
    require(1 <= len(history) <= 32, "need one to 32 observations from this scene")
    state, images, pads = zip(*history)
    t = len(images) - 1
    rgb = np.stack([images[i] for i in frames(t, window)])
    touch = np.stack([pads[i] for i in _index(t, np.arange(-31, 1))])
    require(rgb.shape == (len(OFFSETS[window]), 2, 256, 256, 3)
            and touch.shape == (32, 2, 28, 16)
            and rgb.dtype == touch.dtype == np.uint8, "incorrect sensor layout")
    return dict(state=condition(state[-1][None])[0].copy(), rgb=rgb, touch=touch)


def temporal_pool(spatial, window):
    """Batch adaptation of bench_visual64_model.temporal_pool (FP32 temporal mean)."""
    import torch

    require(window in WINDOWS, "invalid visual window")
    count = len(OFFSETS[window])
    n = len(spatial)
    require(n > 0 and spatial.shape == (n, 2 * (count // 2) * 16, 1024)
            and spatial.dtype == torch.float16, "unexpected spatial token layout")
    if count == 4:
        return spatial
    groups = spatial.reshape(n, 2, 2, count // 4, 4, 4, 1024)
    return groups.mean(dim=3, dtype=torch.float32).reshape(n, 64, 1024).half()


def visual_tokens(vm, rgb, index, window):
    from tacmind_features import visual_tokens as encode

    require(window in WINDOWS and index.ndim == 2 and index.shape[1] == len(OFFSETS[window]),
            "clip length and model window disagree")
    return temporal_pool(encode(vm, rgb, index), window)


def statistics(q, y):
    from openvitac_fm import statistics as fit

    require(y.shape == (len(q), 16, 8) and y.dtype == np.float32 and np.isfinite(y).all(),
            "expected 16x8 physical actions")
    return fit(condition(q), y)


def normalize(q, norm):
    import torch

    require(q.ndim == 2 and q.shape[1:] == norm["cm"].shape == norm["cs"].shape == (9,)
            and q.dtype == torch.float32, "expected current-state conditions")
    return (q - norm["cm"]) / norm["cs"]


def denormalize(x, norm):
    import torch

    require(x.ndim == 3 and x.shape[1:] == (16, 8)
            and norm["ym"].shape == norm["ys"].shape == (8,)
            and x.dtype == torch.float32, "expected FP32 action chunks")
    return x * norm["ys"] + norm["ym"]
