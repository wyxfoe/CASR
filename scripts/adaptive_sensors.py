"""Shared causal observation packing and frozen sensor outputs.

The simulator can import pack_history without importing torch. Camera and finger
orders are preserved. Token axes are camera, time, row, column for video and
finger, time for touch. The policy owns every trainable projection and mask.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scripts.table3.spec import PARENT, current_only, parent


PAST_OFFSETS = tuple(range(-31, 0, 2))
RGB_OFFSETS = PAST_OFFSETS + (0,)
TOUCH_OFFSETS = tuple(range(-31, 1))
MODES = ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def window_indices(t, start=0):
    """Return absolute RGB and pad rows, plus available history in control ticks.

    A truncated segment repeats its first observation on the left. At the very
    first tick the 16 placeholder images are never sent to the history encoder.
    """
    t, start = np.asarray(t), np.asarray(start)
    _require(t.ndim <= 1 and start.shape in ((), t.shape)
             and t.dtype.kind in "iu" and start.dtype.kind in "iu", "integer ticks required")
    t, start = t.astype(np.int64), start.astype(np.int64)
    _require(np.all(start >= 0) and np.all(t >= start), "tick before segment start")
    hist = np.maximum(t[..., None] + TOUCH_OFFSETS, start[..., None])
    rgb = np.concatenate((hist[..., ::2], hist[..., -1:]), axis=-1)
    return rgb, hist, np.minimum(t - start, 31)


def pack_history(history):
    """Pack 1..32 consecutive observations of this segment, oldest first."""
    _require(1 <= len(history) <= 32, "expected 1..32 observations")
    states, images, pads = zip(*history)
    state = states[-1]
    _require(state.shape in ((8,), (9,)) and state.dtype == np.float32
             and np.isfinite(state).all(), "expected finite float32 S3 state")
    _require(all(x.shape == (2, 256, 256, 3) and x.dtype == np.uint8 for x in images)
             and all(x.shape == (2, 28, 16) and x.dtype == np.uint8 for x in pads),
             "unexpected camera or pad layout")
    vi, ti, length = window_indices(len(history) - 1)
    return dict(state=state.copy(), rgb=np.stack([images[i] for i in vi]),
                touch=np.stack([pads[i] for i in ti]), length=length)


def load_sensor(path, device):
    """Strictly restore a continuous AE with task-local calibration, no decoder."""
    import torch
    from train_tactile_vqvae import TactileEncoder
    from tacloop.tactile_tokenizer import TemporalVQVAE

    ckpt = path if isinstance(path, dict) else torch.load(path, map_location="cpu", weights_only=True)
    _require(set(ckpt) == {"enc", "vq", "rest", "scale"}, "unexpected sensor.pt fields")
    rest, scale = ckpt["rest"], float(ckpt["scale"])
    _require(isinstance(rest, torch.Tensor) and rest.dtype == torch.float32
             and rest.shape == (2, 28, 16) and torch.isfinite(rest).all()
             and math.isfinite(scale) and scale > 0, "invalid tactile calibration")
    net = torch.nn.ModuleDict(dict(enc=TactileEncoder(), vq=TemporalVQVAE(k=4, n_codes=64)))
    for key, module in net.items():
        module.load_state_dict(ckpt[key], strict=True)
        _require(all(torch.isfinite(x).all() for x in module.state_dict().values()),
                 "nonfinite sensor weight")
    net["vq"].set_ema_enabled(False)
    return net.eval().requires_grad_(False).to(device), rest.detach().to(device), scale


@lru_cache(maxsize=8)
def _positions(device):
    # Match FrozenTactileTokenizer, which constructs sinusoidal codes on CPU.
    from sim_touch_codes import token_positions
    return token_positions(device)


def tactile_tokens(net, rest, scale, touch):
    """One spatial pass. E is the last frame before the temporal convolution."""
    import torch
    import torch.nn.functional as F

    b = len(touch)
    _require(touch.shape in ((b, 32, 2, 28, 16), (b, 32, 2, 224, 128))
             and touch.dtype == torch.uint8 and rest.shape == (2, 28, 16)
             and rest.dtype == torch.float32 and math.isfinite(scale) and scale > 0,
             "invalid tactile windows or calibration")
    with torch.no_grad(), torch.autocast(touch.device.type, enabled=False):
        x = touch.transpose(1, 2).contiguous()
        if x.size(-1) == 16:
            # Recog and Uni use the original pixel expansion and FP32 pool.
            # Their rounding differs slightly from simply dividing by 255.
            x = x.repeat_interleave(8, -1).repeat_interleave(8, -2)
        x = F.avg_pool2d(x.reshape(-1, 1, 224, 128).float().div_(255), 8)
        x = (x.view(b, 2, 32, 1, 28, 16) - rest.view(1, 2, 1, 1, 28, 16)) / scale
        spatial = net["enc"](x.flatten(0, 1))
        _require(spatial.shape == (2 * b, 32, 64), "incorrect spatial CNN layout")
        instant = spatial[:, -1].reshape(b, 2, 64)
        latent = net["vq"].encoder(spatial.transpose(1, 2)).transpose(1, 2)
        _require(latent.shape == (2 * b, 8, 64), "incorrect continuous AE layout")
        tokens = F.pad(latent.reshape(b, 16, 64), (0, 448)) + _positions(touch.device)
        return tokens.half(), instant.half()


def visual_tokens(vm, clip):
    """Encode one independent 4- or 16-frame RGB clip, before learned positions."""
    import torch

    b, n = clip.shape[:2]
    _require(n in (4, 16) and clip.shape == (b, n, 2, 256, 256, 3)
             and clip.dtype == torch.uint8, "unexpected video layout")
    with torch.no_grad():
        x = clip.permute(0, 2, 1, 5, 3, 4).contiguous().float().div_(255)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            spatial = vm.encode_pooled(x).half()
        _require(spatial.shape == (b, n * 16, 1024), "unexpected JEPA token count")
        if n == 4:
            return spatial
        # Within each camera and cell average slots 0..3 and 4..7 separately.
        groups = spatial.reshape(b, 2, 2, 4, 16, 1024)
        return groups.mean(3, dtype=torch.float32).reshape(b, 64, 1024).half()


def encode(vm, net, rest, scale, rgb, touch, length, *, mode=None):
    """Encode batched torch packets once per plan, or all branches for a cache."""
    import torch

    b = len(rgb)
    _require(mode is None or mode in MODES or mode in PARENT, "unknown adaptive mode")
    _require(b > 0 and rgb.shape == (b, 17, 2, 256, 256, 3) and rgb.dtype == torch.uint8
             and length.shape == (b,) and length.dtype == torch.int64
             and length.device == rgb.device, "incorrect RGB packet or length")
    _require(((length >= 0) & (length <= 31)).all(), "history length outside 0..31")
    current = visual_tokens(vm, rgb[:, -1:].expand(-1, 4, -1, -1, -1, -1))
    out = dict(current=current, length=length)
    if not current_only(mode):
        valid = (length > 0).nonzero(as_tuple=True)[0]
        if len(valid) == b:
            past = visual_tokens(vm, rgb[:, :-1])
        else:
            past = torch.zeros_like(current)
            if len(valid):
                past[valid] = visual_tokens(vm, rgb[valid, :-1])
        out["past"] = past
    if parent(mode) != "V":
        _require(len(touch) == b and touch.device == rest.device == rgb.device,
                 "mismatched tactile batch or device")
        out["touch"], instant = tactile_tokens(net, rest, scale, touch)
        if mode not in PARENT:
            out["instant"] = instant
    return out


def encode_sequence(vm, net, rest, scale, rgb, touch, t, *, start=0, mode=None):
    """Gather many windows from device-resident [T,2,...] arrays. t is a CPU vector."""
    import torch

    vi, ti, length = window_indices(t, start)
    _require(vi.ndim == 2 and len(vi) and vi[:, -1].max() < len(rgb),
             "invalid sequence indices")
    if current_only(mode):
        vi = np.broadcast_to(vi[:, -1:], vi.shape).copy()
    pads = None
    if parent(mode) != "V":
        _require(len(touch) == len(rgb), "unaligned streams")
        pads = touch[torch.as_tensor(ti, device=touch.device)]
    clips = rgb[torch.as_tensor(vi, device=rgb.device)]
    return encode(vm, net, rest, scale, clips, pads,
                  torch.as_tensor(length, device=rgb.device), mode=mode)
