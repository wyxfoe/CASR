"""One adaptive read after block 1 of the ordinary S3 flow transformer.

The caller supplies projected memory and adds the returned delta once. NH gets
the two *current* slots in the history argument. Only the caller can enforce
that provenance. No action position is added here. POS uses fixed positions
solely as the action input to the gates.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")
DIM, HEADS, SLOTS = 512, 8, 16


class _Attention(nn.Module):
    """As in CASR, concatenate the heads directly after SDPA."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(DIM, DIM)
        self.k = nn.Linear(DIM, DIM)
        self.v = nn.Linear(DIM, DIM)

    def forward(self, x, memory):
        def split(tensor):
            return tensor.unflatten(-1, (HEADS, DIM // HEADS)).transpose(1, 2)

        heads = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(memory)), split(self.v(memory))
        )
        return heads.transpose(1, 2).flatten(2)


class _Gate(nn.Module):
    def __init__(self, *, static, touch):
        super().__init__()
        if static:
            self.logit = nn.Parameter(torch.zeros(1))
        else:
            self.mlp = nn.Sequential(
                nn.Linear((4 if touch else 2) * DIM, 64), nn.SiLU(), nn.Linear(64, 1)
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, action, current, tactile=None):
        if hasattr(self, "logit"):
            return self.logit.sigmoid().expand(*action.shape[:2], 1)
        parts = [action, current.expand_as(action)]
        if tactile is not None:
            parts.append(tactile.expand(-1, action.size(1), -1))
        logits = self.mlp(torch.cat(parts, dim=-1))
        # Keep the sigmoid in FP32 under mixed precision, including near 1.
        if logits.dtype in (torch.bfloat16, torch.float16):
            logits = logits.float()
        return logits.sigmoid()


def _positions():
    angle = torch.arange(SLOTS)[:, None] * torch.exp(
        -math.log(10000.0) * torch.arange(0, DIM, 2) / DIM
    )
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)[None]


class AdaptiveReadout(nn.Module):
    """Active parameters only. Mode must also be checked at checkpoint load.

    Optional observer records graph tensors for the latest call. In SS/SD,
    a and u are the same tensor. route_f and route_q are distinct views on
    its outgoing edges, so their adjoints isolate the two contributions
    without detaching or changing the action graph. h_read isolates the
    readout's input derivative from the caller's identity connection.
    """

    def __init__(self, mode, *, ablation=None):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"expected one of {MODES}, got {mode!r}")
        self.mode = mode
        if ablation is not None:
            from scripts.table3.spec import PARENT
            if PARENT.get(ablation) != mode:
                raise ValueError("wrong parent for Table 3")
        self.ablation = ablation
        self.post_retrieval = mode == "DPX" or ablation == "NF_POST"
        self.observer = None
        self.shared = mode in ("SS", "SD")
        self.static = mode in ("SS", "IS")
        self.direct = mode not in ("V", "NF")
        self.correction = mode not in ("V", "D")

        self.norm_h = nn.LayerNorm(DIM)
        self.norm_x = nn.LayerNorm(DIM)
        self.norm_m = nn.LayerNorm(DIM)
        self.norm_q = nn.LayerNorm(DIM)
        self.norm_out = nn.LayerNorm(DIM)
        self.attn_cur = _Attention()
        self.attn_hist = _Attention()
        self.ff = nn.Sequential(nn.Linear(DIM, 2 * DIM), nn.GELU(), nn.Linear(2 * DIM, DIM))
        self.out = nn.Linear(DIM, DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        self.gate_h = _Gate(static=self.static, touch=False)
        if mode != "V":
            self.norm_z = nn.LayerNorm(DIM)
        if self.direct:
            self.attn_f = _Attention()
            self.instant = nn.Linear(2 * 64, DIM)
            self.gate_f = _Gate(static=self.static, touch=True)
        if self.correction:
            if not self.shared:
                self.attn_q = _Attention()
            self.gate_q = _Gate(static=self.static, touch=True)
        if mode == "POS":
            self.register_buffer("positions", _positions(), persistent=False)

    def forward(self, h, z, mem):
        touch, instant = z
        m0, history, valid = mem
        batch = h.size(0)
        if h.shape != (batch, SLOTS, DIM) or m0.shape != (batch, 32, DIM):
            raise ValueError("expected H [B,16,512] and current memory [B,32,512]")
        if history.shape != (batch, 64, DIM) or valid.shape != (batch,) or valid.dtype != torch.bool:
            raise ValueError("expected history [B,64,512] and boolean validity [B]")
        if self.mode != "V" and (touch is None or touch.shape != (batch, 16, DIM)):
            raise ValueError("expected finger-major touch [B,16,512]")
        if self.direct and (instant is None or instant.shape != (batch, 2, 64)):
            raise ValueError("expected instantaneous touch [B,2,64]")

        sink = self.observer
        h_read = h.view_as(h) if sink is not None else h
        hn = self.norm_h(h_read)
        c = self.attn_cur(hn, self.norm_m(m0))
        x = self.norm_x(h_read + c)

        action = hn
        if self.mode == "POS":
            action = self.norm_h(self.positions).expand_as(hn)
        current = None if self.static else m0.mean(1, keepdim=True)
        gh = self.gate_h(action, current)
        z_summary = None
        if self.mode != "V":
            # The feature cache is FP16 even for FP32 probes and deployment.
            touch = touch.to(self.norm_z.weight.dtype)
            zn = self.norm_z(touch)
            if not self.static:
                # Frozen AE tokens are finger-major. Only the gates see means.
                z_summary = touch.unflatten(1, (2, 8)).mean(2).reshape(batch, 1, 2 * DIM)

        y = c
        if self.direct:
            a = self.attn_f(x, zn)
            route_f = a.view_as(a) if sink is not None else a
            f = route_f + self.instant(instant.flatten(1).to(self.instant.weight.dtype))[:, None]
            gf = self.gate_f(action, current, z_summary)
            y = y + gf * f

        query_input = x
        if self.correction:
            if self.ablation == "NF_SHARED":
                u = self.attn_q(x.mean(dim=1, keepdim=True), zn).expand(-1, SLOTS, -1)
            else:
                u = a if self.shared else self.attn_q(x, zn)
            route_q = u.view_as(u) if sink is not None else u
            gq = self.gate_q(action, current, z_summary)
            correction = gq * route_q
            if not self.post_retrieval:
                query_input = x + correction

        q = self.norm_q(query_input)
        # Sanitize invalid rows before normalization. No all-masked softmax.
        invalid = ~valid[:, None, None]
        safe = history.masked_fill(invalid, 0)
        r = self.attn_hist(q, self.norm_m(safe))
        extra = r + correction if self.post_retrieval else r
        y = y + (gh * extra).masked_fill(invalid, 0)
        delta = self.out(y + self.ff(self.norm_out(y)))

        if sink is not None:
            for key in ("z", "z_summary", "a", "route_f", "f", "gf", "u", "route_q", "gq"):
                sink.pop(key, None)
            sink.update(h=h, h_read=h_read, x=x, c=c, m0=m0, q=q, r=r, gh=gh,
                        y=y, delta=delta, valid=valid)
            if self.mode != "V":
                sink.update(z=touch)
            if z_summary is not None:
                sink.update(z_summary=z_summary)
            if self.direct:
                sink.update(a=a, route_f=route_f, f=f, gf=gf)
            if self.correction:
                sink.update(u=u, route_q=route_q, gq=gq)
        return delta
