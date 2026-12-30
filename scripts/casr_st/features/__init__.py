"""Causal Recog 07 windows and the pre-projection history ablation.

The simulator needs NumPy only. Torch is local to the feature operation.
"""

import numpy as np

from scripts.casr_st.spec import DIRECT_TEMPORAL

__all__ = ("window_indices", "spatial_average")

_PAST = {"long": tuple(range(-31, 0, 2)), "short": tuple(range(-16, 0))}
if DIRECT_TEMPORAL:
    # Keep the native packet width. Only the last pair is sent over the
    # wire and only this pair is encoded (a four-frame repeated clip).
    _PAST["current"] = (0,) * 16
_TOUCH = tuple(range(-31, 1))


def window_indices(t, start=0, *, visual_sampling):
    """Return absolute RGB[17], touch[32] and available control ticks, all int64.

    A vector of ticks accepts either one segment start or a start per row.
    RGB ends with the independent current frame. At reset the first 16 entries
    are placeholders and length is zero, so the history encoder skips the row.
    """
    if not isinstance(visual_sampling, str) or visual_sampling not in _PAST:
        raise ValueError(f"visual_sampling must be one of {tuple(_PAST)}")
    t, start = np.asarray(t), np.asarray(start)
    if (t.ndim > 1 or start.shape not in ((), t.shape)
            or t.dtype.kind not in "iu" or start.dtype.kind not in "iu"):
        raise ValueError("expected integer ticks and a scalar or matching segment start")
    # Convert before adding negative offsets, including for unsigned clocks.
    t, start = t.astype(np.int64, copy=False), start.astype(np.int64, copy=False)
    if np.any(start < 0) or np.any(t < start):
        raise ValueError("expected 0 <= start <= t within the int64 range")
    rgb = np.maximum(t[..., None] + (_PAST[visual_sampling] + (0,)), start[..., None])
    touch = np.maximum(t[..., None] + _TOUCH, start[..., None])
    return rgb, touch, np.minimum(t - start, 31)


def spatial_average(past):
    """Broadcast the FP32 mean of each camera and time slot over its 4x4 grid.

    Apply once to unprojected past features, before adding position embeddings.
    The shared input bank is never modified.
    """
    import torch

    if not isinstance(past, torch.Tensor) or past.ndim != 3 or past.shape[1:] != (64, 1024):
        raise ValueError("expected past [B, 64, 1024]")
    groups = past.float().reshape(len(past), 2, 2, 16, 1024)
    return groups.mean(dim=3, keepdim=True).expand_as(groups).reshape_as(past)
