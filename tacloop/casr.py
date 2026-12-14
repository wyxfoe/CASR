"""Contact-conditioned, action-queryable video retrieval (CASR).

The contribution is not "fuse touch into the policy". It is that the *query used to
read the video memory* is produced jointly from the tactile sequence and the action
hidden that is still being refined. Three relations are established explicitly:

    touch  -> action :  C_h = Attn(H, Z, Z)
    action -> video  :  C_v = Attn(Q, M, M)      with Q = LN(H + C_h)
    touch  -> video  :  only through Q, never as a separate parallel condition

`fusion` switches which of those relations are active, so the mechanism screen can
isolate each one. The parameter set is identical in every arm: an unused branch keeps
its weights (they simply receive no gradient), so parameter-count differences cannot
explain a result.

    fusion="vision"    video  read only                     (no tactile anywhere)
    fusion="parallel"  video  read + tactile residual       (touch bypasses the query)
    fusion="query"     tactile-modulated query, no residual (the CASR line)
    fusion="hybrid"    tactile-modulated query + residual   (superset control)
"""

import torch
from torch import nn
from torch.nn import functional as F

FUSION_MODES = ("vision", "parallel", "query", "hybrid")


class CASR(nn.Module):
    def __init__(self, dim=512, heads=8, dropout=0.0, zero_init_out=True,
                 fusion="hybrid"):
        super().__init__()
        if fusion not in FUSION_MODES:
            raise ValueError(f"fusion must be one of {FUSION_MODES}, got {fusion!r}")
        self.dim = dim
        self.heads = heads
        self.fusion = fusion

        # touch -> action
        self.q_act = nn.Linear(dim, dim)
        self.k_tac = nn.Linear(dim, dim)
        self.v_tac = nn.Linear(dim, dim)

        # action(+touch) -> video
        self.q_vid = nn.Linear(dim, dim)
        self.k_vid = nn.Linear(dim, dim)
        self.v_vid = nn.Linear(dim, dim)

        self.norm_h = nn.LayerNorm(dim)
        self.norm_z = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)

        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        # Gate on the direct tactile residual (parallel/hybrid only). Learned, so the
        # report can quote what the model actually chose to use.
        self.tac_gate = nn.Parameter(torch.ones(1))

        if zero_init_out:
            # Start as an identity map, mirroring VT-MUSE's small initial gate so the
            # auxiliary readout cannot destabilise early training.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    @property
    def uses_tactile_query(self):
        return self.fusion in ("query", "hybrid")

    @property
    def uses_tactile_residual(self):
        return self.fusion in ("parallel", "hybrid")

    def _mha(self, q, k, v, mask=None, return_attn=False):
        B, Nq, _ = q.shape
        Nk = k.shape[1]
        h = self.heads
        d = self.dim // h
        q = q.reshape(B, Nq, h, d).transpose(1, 2)
        k = k.reshape(B, Nk, h, d).transpose(1, 2)
        v = v.reshape(B, Nk, h, d).transpose(1, 2)
        if mask is not None:
            # mask: (B, Nk) bool, True = valid
            mask = mask[:, None, None, :].expand(B, h, Nq, Nk)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, Nq, self.dim)
        if not return_attn:
            return out
        # Re-derived for diagnostics only; not on the gradient path.
        with torch.no_grad():
            w = (q @ k.transpose(-1, -2)) / (d ** 0.5)
            if mask is not None:
                w = w.masked_fill(~mask, float("-inf"))
            w = w.softmax(-1)
            if mask is not None:
                w = w.masked_fill(~mask, 0.0)
        return out, w

    def forward(self, h, z_tac, mem, mem_mask=None, return_attn=False, *,
                return_query_norm=False):
        """
        h       : (B, Na, d)  the action hidden the query is built from
        z_tac   : (B, Nt, d)  tactile tokens (frozen tokenizer embeddings)
        mem     : (B, Nv, d)  video spatio-temporal memory (frozen JEPA)
        mem_mask: (B, Nv) bool, optional validity mask
        returns : (B, Na, d) read-out evidence, to be added to h by the caller
        """
        hn = self.norm_h(h)
        zn = self.norm_z(z_tac)

        # touch -> action. Always computed: in "vision"/"parallel" it is either
        # discarded (vision) or used as the residual only (parallel).
        c_h = self._mha(self.q_act(hn), self.k_tac(zn), self.v_tac(zn))

        if self.uses_tactile_query:
            q = self.norm_q(hn + self.drop(c_h))
        else:
            q = self.norm_q(hn)

        mn = self.norm_m(mem)
        video_query = self.q_vid(q)
        video = self._mha(video_query, self.k_vid(mn), self.v_vid(mn), mem_mask,
                          return_attn=return_attn)
        c_v, attn = video if return_attn else (video, None)

        y = c_v
        if self.uses_tactile_residual:
            y = y + self.tac_gate * self.drop(c_h)

        y = self.drop(self.ff(self.norm_out(y))) + y
        y = self.out(y)
        if return_attn:
            info = {"video": attn, "residual_gate": self.tac_gate.detach()}
            if return_query_norm:
                info["query_norm"] = video_query.detach().float().norm(dim=-1)
            return y, info
        return y
