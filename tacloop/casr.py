"""Contact-conditioned, action-queryable video retrieval (CASR).

The contribution is not "fuse touch into the policy". It is that the *query used to
read the video memory* is produced jointly from the tactile sequence and the action
hidden that is still being refined. Three relations are established explicitly:

    touch  -> action :  C_h = Attn(H, Z, Z)
    action -> video  :  C_v = Attn(Q, M, M)      with Q = LN(H + C_h)
    touch  -> video  :  only through Q, never as a separate parallel condition

Differences from VT-MUSE, stated precisely (see README):
  * VT-MUSE's policy-stage query is X_act alone; tactile is used in its
    representation-learning stage. Here tactile enters the action-side query.
  * VT-MUSE reads at two fixed layers. Here the read is repeated inside a
    weight-shared loop with an updated H each round.
"""

import torch
from torch import nn
from torch.nn import functional as F


class CASR(nn.Module):
    def __init__(self, dim=512, heads=8, dropout=0.0, zero_init_out=True):
        super().__init__()
        self.dim = dim
        self.heads = heads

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

        if zero_init_out:
            # Start as an identity map, mirroring VT-MUSE's small initial gate so the
            # auxiliary readout cannot destabilise early training.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def _mha(self, q, k, v, mask=None):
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
        return out.transpose(1, 2).reshape(B, Nq, self.dim)

    def forward(self, h, z_tac, mem, mem_mask=None, return_attn=False):
        """
        h       : (B, Na, d)  current action hidden (changes every loop)
        z_tac   : (B, Nt, d)  tactile tokens (frozen tokenizer embeddings)
        mem     : (B, Nv, d)  video spatio-temporal memory (frozen JEPA)
        mem_mask: (B, Nv) bool, optional validity mask
        returns : (B, Na, d) read-out evidence, to be added to h by the caller
        """
        hn = self.norm_h(h)
        zn = self.norm_z(z_tac)
        c_h = self._mha(self.q_act(hn), self.k_tac(zn), self.v_tac(zn))   # touch -> action
        q = self.norm_q(hn + self.drop(c_h))                              # tactile-modulated query

        mn = self.norm_m(mem)
        c_v = self._mha(self.q_vid(q), self.k_vid(mn), self.v_vid(mn), mem_mask)  # -> video

        y = self.drop(c_v) + self.drop(self.ff(self.norm_out(c_v)))
        return self.out(y)
