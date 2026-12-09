"""Step ②: frozen V-JEPA 2 -> addressable spatio-temporal memory.

Keeps the temporal slot, the spatial position and the camera id explicitly, so the
tactile-conditioned query in the loop can address a specific place in history.
This replaces the branch behaviour of collapsing 2 frames into 320 mixed tokens.
"""
import glob

import torch
import torch.nn as nn
from transformers import AutoModel

JEPA_DIR = "/home/sia/Workspace/model/models--facebook--vjepa2-vitl-fpc32-256-diving48"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class VideoMemory(nn.Module):
    """(B, C, T, 3, H, W) -> (B, C*T*P, d) with camera/time/space embeddings."""

    def __init__(self, dim=512, n_cam=2, t_slots=16, grid=16, pool=4, freeze=True):
        super().__init__()
        snap = glob.glob(JEPA_DIR + "/snapshots/*")[0]
        self.jepa = AutoModel.from_pretrained(snap)
        for p in self.jepa.parameters():
            p.requires_grad = False
        self.jepa.eval()

        self.pool = pool
        self.sp = grid // pool                      # pooled spatial positions per frame
        self.n_tok = n_cam * t_slots * self.sp * self.sp
        self.proj = nn.Linear(1024, dim)
        self.cam_emb = nn.Parameter(torch.zeros(n_cam, dim))
        self.time_emb = nn.Parameter(torch.zeros(t_slots, dim))
        self.pos_emb = nn.Parameter(torch.zeros(self.sp * self.sp, dim))
        nn.init.normal_(self.cam_emb, std=0.02)
        nn.init.normal_(self.time_emb, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)

        self.register_buffer("mean", torch.tensor(MEAN).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 1, 3, 1, 1))

    @torch.no_grad()
    def encode(self, cams):
        """cams: (B, C, T, 3, H, W) in [0,1]. Returns raw JEPA tokens (B, C, T', P, 1024)."""
        B, C, T = cams.shape[:3]
        x = cams.reshape(B * C, T, *cams.shape[3:])
        x = (x - self.mean) / self.std
        h = self.jepa.encoder(x).last_hidden_state        # (B*C, T'*P, 1024)
        Tt = h.shape[1] // (16 * 16)
        h = h.reshape(B, C, Tt, 16, 16, -1)
        return h

    def forward(self, cams, mem_valid=None):
        with torch.no_grad():
            h = self.encode(cams)                          # (B, C, T', 16, 16, 1024)
        B, C, Tt = h.shape[:3]
        p = self.pool
        h = h.reshape(B, C, Tt, self.sp, p, self.sp, p, -1).mean((4, 6))   # (B,C,T',sp,sp,1024)
        tok = self.proj(h)                                                  # (B,C,T',sp,sp,d)
        tok = tok + self.cam_emb[:C].view(1, C, 1, 1, 1, -1)
        tok = tok + self.time_emb[:Tt].view(1, 1, Tt, 1, 1, -1)
        tok = tok + self.pos_emb.view(1, 1, 1, self.sp, self.sp, -1)
        mem = tok.reshape(B, C * Tt * self.sp * self.sp, -1)                # (B, N, d)
        idx = {}
        idx["cam"] = torch.arange(C).repeat_interleave(Tt * self.sp * self.sp)
        idx["time"] = torch.arange(Tt).repeat_interleave(self.sp * self.sp).repeat(C)
        return mem, idx


if __name__ == "__main__":
    m = VideoMemory().cuda().eval()
    x = torch.rand(2, 2, 32, 3, 256, 256, device="cuda")
    mem, idx = m(x)
    print("memory", tuple(mem.shape), "tokens/camera/time:", m.sp ** 2)
    print("param count trainable:", sum(p.numel() for p in m.parameters() if p.requires_grad))
