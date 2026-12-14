"""Weight-shared looped action backbone with a CASR read every round.

The loop is not "a deeper DiT". Each round the action hidden is updated and then
*re-uses the updated hidden as the query* for a fresh read of the same video memory.
That re-query is the mechanism; parameter sharing is a secondary design choice and
its latency benefit must be measured separately (see README).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .casr import CASR

# How the query that reads the video memory is chosen on each loop.
#   refresh : use the action hidden updated by the previous loop   (CASR line)
#   fixed   : use the initial hidden H0 every round, never detached (no re-query)
#   reuse   : read once on the first round, then reuse that evidence (efficiency)
READ_MODES = ("refresh", "fixed", "reuse")


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class AdaLNBlock(nn.Module):
    """DiT block. Modulation is zero-initialised *after* any outer init (see .finalize())."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0, n_loops=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, dim))

    def finalize(self):
        """Call after any global weight init so zero-init actually survives."""
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, t_emb, loop_idx):
        mod = self.ada(F.silu(t_emb + self.loop_emb[loop_idx].unsqueeze(0)))
        s1, sc1, g1, s2, sc2, g2 = mod.chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1.unsqueeze(1) * a
        h = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.mlp(h)
        return x


class LoopedFlowTransformer(nn.Module):
    """x_tau (B,H,Da) -> velocity (B,H,Da), reading video memory K times."""

    def __init__(self, action_dim, cond_dim, dim=512, heads=8, num_blocks=3,
                 n_loops=4, mlp_ratio=4.0, dropout=0.0, time_embed_dim=256, n_slots=16,
                 fusion="hybrid", read_mode="refresh"):
        super().__init__()
        # Keep every loop setting at the same effective depth (12), so K=1 (12
        # distinct blocks) and K=4 (3 shared blocks replayed) differ only in
        # whether the weights are shared and re-read, not in depth.
        if num_blocks * n_loops != 12:
            num_blocks = max(1, 12 // n_loops)
        if read_mode not in READ_MODES:
            raise ValueError(f"read_mode must be one of {READ_MODES}, got {read_mode!r}")
        self.n_loops = n_loops
        self.read_mode = read_mode

        self.in_proj = nn.Linear(action_dim, dim)
        # Without a per-slot embedding the action stack is exchangeable: self-attention
        # is permutation-equivariant, so slot 1 and slot 16 are indistinguishable.
        self.slot_emb = nn.Parameter(torch.randn(n_slots, dim) * 0.02)
        self.cond_proj = nn.Linear(cond_dim, dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, dim), nn.SiLU(), nn.Linear(dim, dim),
        )
        self.casr = CASR(dim, heads, dropout=dropout, fusion=fusion)
        self.blocks = nn.ModuleList([
            AdaLNBlock(dim, heads, mlp_ratio, dropout, n_loops) for _ in range(num_blocks)
        ])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, action_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        for b in self.blocks:
            b.finalize()

    def finalize(self):
        for b in self.blocks:
            b.finalize()

    def forward(self, x_tau, tau, z_tac, mem, state, mem_mask=None,
                return_readouts=False, return_attn=False, *, return_diagnostics=False):
        """
        x_tau : (B,H,Da)  noisy action
        tau   : (B,)
        z_tac : (B,Nt,d)  tactile code embeddings (frozen tokenizer)
        mem   : (B,Nv,d)  video memory (frozen JEPA)
        state : (B,Ds)    proprioception

        With return_diagnostics, return (velocity, diagnostics), with a detached
        video map (B, heads, H, Nv) and query_norm (B, H) for each loop. Reuse
        reports the first loop's read at every loop that consumes it.
        """
        h = self.in_proj(x_tau) + self.slot_emb[: x_tau.shape[1]].unsqueeze(0)
        h0 = h   # "fixed" read_mode keeps querying from here, never detached
        # state conditioning must broadcast per sample, not cross samples:
        # (B,dim) + (B,1,dim) silently becomes (B,B,dim) and mixes the batch.
        cond = self.cond_proj(state)
        t_emb = self.time_mlp(timestep_embedding(tau, self.time_mlp[0].in_features))
        t_emb = t_emb + cond

        readouts, attns, diagnostics = [], [], []
        need_attn = return_attn or return_diagnostics
        reused = None
        for k in range(self.n_loops):
            if self.read_mode == "reuse" and reused is not None:
                evidence = reused
            else:
                query_source = h0 if self.read_mode == "fixed" else h
                out = self.casr(query_source, z_tac, mem, mem_mask, return_attn=need_attn,
                                return_query_norm=return_diagnostics)
                if need_attn:
                    evidence, attn = out
                    if return_attn:
                        attns.append(attn)
                else:
                    evidence = out
                if self.read_mode == "reuse":
                    reused = evidence
            if return_diagnostics:
                diagnostics.append({"video": attn["video"], "query_norm": attn["query_norm"]})
            h = h + evidence
            if return_readouts:
                readouts.append(evidence.detach())
            for blk in self.blocks:
                h = blk(h, t_emb, k)

        v = self.out_proj(self.out_norm(h))
        if return_diagnostics:
            return v, diagnostics
        if return_attn:
            return v, attns
        return (v, readouts) if return_readouts else v
