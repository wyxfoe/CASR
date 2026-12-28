"""Functional reference for the archived four-block velocity field.

All parameters are read from the checkpoint. No Module, native forward, hook,
policy trainer or intervention helper is used in this reference.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def linear(weights, name, x):
    return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])


def norm(weights, name, x):
    return F.layer_norm(x, (x.shape[-1],), weights[name + ".weight"], weights[name + ".bias"], 1e-5)


def heads(x):
    return x.unflatten(-1, (8, 64)).transpose(1, 2)


def merge(x):
    return x.transpose(1, 2).flatten(2)


def explicit_attention(q, k, v):
    # The key index is the last dimension, independently for each head and slot.
    prob = ((q @ k.transpose(-1, -2)) / math.sqrt(64)).softmax(-1)
    return prob @ v, prob


def attention(q, k, v, explicit):
    if explicit:
        return merge(explicit_attention(q, k, v)[0])
    return merge(F.scaled_dot_product_attention(q, k, v))


def rotary(x):
    # The external implementation constructs one width-512 cache, then slices
    # its contiguous frequency pairs across heads. It does not restart per head.
    phase = 1.0 / (10000 ** (torch.arange(0, 512, 2).float() / 512))
    phase = torch.arange(16).float()[:, None] * phase[None]
    angle = phase.reshape(16, 8, 32).transpose(0, 1)[None]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * angle.cos() - b * angle.sin(),
                        b * angle.cos() + a * angle.sin()), -1).flatten(-2)


def project(weights, video):
    # Flattened token address is (camera * 2 + time) * 16 + row * 4 + col.
    h = linear(weights, "memory.proj", video)
    i = torch.arange(64)
    return (h + weights["memory.cam_emb"][i // 32]
            + weights["memory.time_emb"][(i // 16) % 2] + weights["memory.pos_emb"][i % 16])


def read(weights, arm, h, z, mem, explicit=True):
    """Use the arm named in the evidence matrix, independent of CASR properties."""
    hn = norm(weights, "casr.norm_h", h)
    zn = norm(weights, "casr.norm_z", z)
    mn = norm(weights, "casr.norm_m", mem)

    def cross(names, query, source):
        q, k, v = (heads(linear(weights, "casr." + name, x))
                   for name, x in zip(names, (query, source, source)))
        return attention(q, k, v, explicit), (q, k, v)

    touch, tqkv = cross(("q_act", "k_tac", "v_tac"), hn, zn)
    qi = hn + touch if arm in ("query", "hybrid") else hn
    q = norm(weights, "casr.norm_q", qi)
    video, vqkv = cross(("q_vid", "k_vid", "v_vid"), q, mn)
    y = video + weights["casr.tac_gate"] * touch if arm in ("parallel", "hybrid") else video
    ff = linear(weights, "casr.ff.0", norm(weights, "casr.norm_out", y))
    before_out = y + linear(weights, "casr.ff.2", F.gelu(ff))
    out = linear(weights, "casr.out", before_out)
    return out, dict(hn=hn, zn=zn, mn=mn, touch=touch, qi=qi, q=q, video=video,
                     y=y, before_out=before_out, out=out, tqkv=tqkv, vqkv=vqkv)


def block(weights, i, h, t, c, explicit):
    name = f"net.transformer_blocks.{i}."
    # One SiLU outside the Sequential, then a second inside it.
    a = linear(weights, name + "ada_ln.1", F.silu(F.silu(t + c)))
    g1, g2, s1, s2, b1, b2 = a[:, None].chunk(6, -1)

    def mod(x, scale, bias):
        return F.layer_norm(x, (512,), eps=1e-6) * (scale + 1) + bias

    packed = linear(weights, name + "attn.qkv", mod(h, s1, b1))
    q, k, v = map(heads, packed.chunk(3, -1))
    q = rotary(norm(weights, name + "attn.q_norm", q))
    k = rotary(norm(weights, name + "attn.k_norm", k))
    h = h + g1 * linear(weights, name + "attn.proj", attention(q, k, v, explicit))
    ff = linear(weights, name + "mlp.fc1", mod(h, s2, b2))
    return h + g2 * linear(weights, name + "mlp.fc2", F.gelu(ff, approximate="tanh"))


def velocity(weights, arm, x, tau, cond, z, mem, explicit=True):
    h = linear(weights, "net.input_proj", x)
    angles = tau[:, None] * torch.exp(torch.arange(128) * (-math.log(10000.) / 127))
    t = torch.cat((angles.sin(), angles.cos()), -1)
    t = linear(weights, "net.time_embed.3", F.mish(linear(weights, "net.time_embed.1", t)))
    c = linear(weights, "net.cond_embed", cond)
    h = block(weights, 0, h, t, c, explicit)
    residual, _ = read(weights, arm, h, z, mem, explicit)
    h = h + residual
    for i in range(1, 4):
        h = block(weights, i, h, t, c, explicit)
    return linear(weights, "net.out_proj", norm(weights, "net.norm", h))


def fm_value(v, target, noise, paired=0):
    delta = v.float() - (target - noise)
    base = delta.square().mean()
    if not paired:
        return base
    # Layout-major, mass-minor. Only the paired arm joints get this extra term.
    a, b, c, d = delta[:paired, :, :7].reshape(-1, 4, 16, 7).unbind(1)
    return base + ((a - b - c + d) / 4).square().mean()
