"""Frozen V-JEPA 2 -> addressable spatio-temporal memory.

Split into two stages on purpose:

    encode_pooled(cams)  -> (B, N, 1024)   frozen, cacheable, ~1 MB per decision
    project(tokens)      -> (B, N, 512)    trainable: proj + camera/time/space emb

Only `encode_pooled` is cached on disk. The projection and the positional
embeddings stay trainable, so a cached tensor never goes stale when they update.
"""
import glob
import os

import torch
import torch.nn as nn
from transformers import AutoModel

# Overridable so the same code runs locally and on a remote box with a
# different checkout layout.
JEPA_DIR = os.environ.get(
    "TACLOOP_JEPA_DIR",
    "/home/sia/Workspace/model/models--facebook--vjepa2-vitl-fpc32-256-diving48",
)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class VideoMemory(nn.Module):
    """(B, C, T, 3, H, W) -> (B, C*T*P, d) with camera/time/space embeddings."""

    def __init__(self, dim=512, n_cam=2, t_slots=16, grid=16, pool=4, raw_dim=1024):
        super().__init__()
        snap = glob.glob(JEPA_DIR + "/snapshots/*")[0]
        self.jepa = AutoModel.from_pretrained(snap)
        for p in self.jepa.parameters():
            p.requires_grad = False
        self.jepa.eval()

        self.pool = pool
        self.sp = grid // pool
        self.n_cam = n_cam
        self.t_slots = t_slots
        self.raw_dim = raw_dim
        self.n_tok = n_cam * t_slots * self.sp * self.sp

        self.proj = nn.Linear(raw_dim, dim)
        self.cam_emb = nn.Parameter(torch.zeros(n_cam, dim))
        self.time_emb = nn.Parameter(torch.zeros(t_slots, dim))
        self.pos_emb = nn.Parameter(torch.zeros(self.sp * self.sp, dim))
        for e in (self.cam_emb, self.time_emb, self.pos_emb):
            nn.init.normal_(e, std=0.02)

        self.register_buffer("mean", torch.tensor(MEAN).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 1, 3, 1, 1))

    def trainable_parameters(self):
        yield from self.proj.parameters()
        yield self.cam_emb
        yield self.time_emb
        yield self.pos_emb

    @torch.no_grad()
    def encode_pooled(self, cams):
        """cams (B,C,T,3,H,W) in [0,1] -> (B, N, raw_dim). Frozen; safe to cache."""
        B, C, T = cams.shape[:3]
        x = cams.reshape(B * C, T, *cams.shape[3:])
        x = (x - self.mean) / self.std
        h = self.jepa.encoder(x).last_hidden_state          # (B*C, T'*P, 1024)
        P = 16 * 16
        Tt = h.shape[1] // P
        h = h.reshape(B, C, Tt, 16, 16, -1)
        p = self.pool
        h = h.reshape(B, C, Tt, self.sp, p, self.sp, p, -1).mean((4, 6))
        return h.reshape(B, C * Tt * self.sp * self.sp, -1)

    def project(self, tok):
        """(B,N,raw_dim) -> (B,N,dim) with camera/time/space embeddings. Trainable."""
        C, Tt, s = self.n_cam, self.t_slots, self.sp
        x = self.proj(tok).reshape(tok.shape[0], C, Tt, s, s, -1)
        x = x + self.cam_emb.view(1, C, 1, 1, 1, -1)
        x = x + self.time_emb.view(1, 1, Tt, 1, 1, -1)
        x = x + self.pos_emb.view(1, 1, 1, s, s, -1)
        return x.reshape(x.shape[0], C * Tt * s * s, -1)

    def forward(self, cams):
        return self.project(self.encode_pooled(cams))


def indices(n_cam=2, t_slots=16, sp=4):
    """Deterministic (camera, time) index per memory token, for readout analysis."""
    cam = torch.arange(n_cam).repeat_interleave(t_slots * sp * sp)
    tim = torch.arange(t_slots).repeat_interleave(sp * sp).repeat(n_cam)
    return {"cam": cam, "time": tim}
