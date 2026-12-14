"""Flow-matching policy over continuous actions, conditioned on CASR video readout.

Flow matching and the transformer loop are two different iterations and are kept
separate: the loop updates the action hidden inside one network call; the ODE
integrator steps the flow. Loop count K and NFE are independent knobs.
"""

import torch
from torch import nn

from .looped_dit import LoopedFlowTransformer
from .normalization import PROPRIO_DIM, PolicyNormalization


class VisuoTactileFlowPolicy(nn.Module):
    def __init__(self, action_dim=8, cond_dim=PROPRIO_DIM, horizon=16, dim=512, heads=8,
                 num_blocks=3, n_loops=4, nfe=10, dropout=0.0, *, norm,
                 fusion="hybrid", read_mode="refresh"):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.nfe = nfe
        self.norm = PolicyNormalization(norm)
        self.model = LoopedFlowTransformer(
            action_dim=action_dim, cond_dim=cond_dim, dim=dim, heads=heads,
            num_blocks=num_blocks, n_loops=n_loops, dropout=dropout,
            fusion=fusion, read_mode=read_mode,
        )

    # ---------------- training ----------------
    def compute_loss(self, act, z_tac, mem, state, mem_mask=None, *, reduction="mean",
                     noise=None, tau=None):
        """Use raw (B,H,Da) actions and raw proprio to compute standardized flow loss."""
        B = act.shape[0]
        x1 = self.norm.action(act)
        x0 = torch.randn_like(x1) if noise is None else noise
        if tau is None:
            tau = torch.rand(B, device=act.device)
        t = tau.view(B, 1, 1)
        x_tau = (1 - t) * x0 + t * x1
        target = x1 - x0
        pred = self.model(x_tau, tau, z_tac, mem, self.norm.proprio(state), mem_mask)
        return nn.functional.mse_loss(pred, target, reduction=reduction)

    # ---------------- inference ----------------
    @torch.no_grad()
    def sample(self, z_tac, mem, state, mem_mask=None, shape=None, *, return_diagnostics=False):
        """Return raw actions and, if requested, diagnostics for each velocity call."""
        state = self.norm.proprio(state)
        B = state.shape[0]
        x = torch.randn(B, self.horizon, self.action_dim, device=state.device, dtype=state.dtype) \
            if shape is None else shape
        diagnostics = []

        def velocity(x, tau):
            out = self.model(x, tau, z_tac, mem, state, mem_mask,
                             return_diagnostics=return_diagnostics)
            if return_diagnostics:
                v, info = out
                diagnostics.append(info)
                return v
            return out

        dt = 1.0 / self.nfe
        for i in range(self.nfe):
            t0 = i * dt
            tm = t0 + dt / 2
            tau0 = torch.full((B,), t0, device=x.device, dtype=x.dtype)
            taum = torch.full((B,), tm, device=x.device, dtype=x.dtype)
            v0 = velocity(x, tau0)
            xm = x + v0 * (dt / 2)
            vm = velocity(xm, taum)
            x = x + vm * dt
        action = self.norm.raw_action(x)
        return (action, diagnostics) if return_diagnostics else action

    def forward(self, act, z_tac, mem, state, mem_mask=None):
        if self.training:
            return self.compute_loss(act, z_tac, mem, state, mem_mask)
        return self.sample(z_tac, mem, state, mem_mask,
                           shape=torch.zeros(act.shape[0], self.horizon, self.action_dim,
                                             device=act.device, dtype=act.dtype))
