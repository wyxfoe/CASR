"""CPU-only tensors. No private records, weights, encoders or worker required."""
from contextlib import ExitStack

import numpy as np
import pytest
import torch
from torch import nn

from scripts.casr_st.features.natural.capture import Capture
from tacloop.adaptive_readout import AdaptiveReadout


class Clock(nn.Module):
    def forward(self, x, tau):
        return x * tau[:, None, None]


@pytest.fixture(scope="module")
def sample_trace():
    cache = {}

    @torch.inference_mode()
    def sample(mode, n=4):
        if (mode, n) in cache:
            return cache[mode, n]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(213)
            read = AdaptiveReadout(mode).eval()
            for gate in ("gate_h", "gate_q", "gate_f"):
                if hasattr(read, gate):
                    nn.init.normal_(getattr(read, gate).mlp[-1].weight, std=.15)
            nn.init.normal_(read.out.weight, std=.01)
            h = torch.randn(1, 16, 512)
            z = (None if mode == "V" else torch.randn(1, 16, 512),
                 torch.randn(1, 2, 64) if mode == "D" else None)
            mem = torch.randn(1, 32, 512), torch.randn(1, 64, 512), torch.ones(1, dtype=torch.bool)
            clock = Clock()
            noise = torch.randn(1, 16, 8)
            cap, spans = Capture(mode), []
            grid = torch.linspace(0, 1, 11)
            times = torch.stack((grid[:-1], grid[:-1] + grid.diff() / 2), 1).flatten()
            baseline = read(h, z, mem)
            with ExitStack() as stack:
                cap.install({"casr": read, "net": clock}, stack)
                for t in times:
                    # Fire a real pre-hook with the native input and scalar time shapes.
                    clock(noise, t[None])
                    read.observer = {}
                    delta = read(h + t, z, mem)
                    if t == 0:
                        assert torch.equal(delta, baseline) and delta.abs().max() > 0
                    inactive = torch.full_like(read.observer["gh"], -1)
                    spans.append(torch.cat([read.observer.get(k, inactive)
                                            for k in ("gf", "gq", "gh")], -1))
                    read.observer = None
            assert not any(m._forward_hooks or m._forward_pre_hooks for m in read.modules())
            assert not clock._forward_pre_hooks
            reply = dict(gates=torch.cat(spans).numpy(), noise=noise[0].numpy(),
                         target=np.ones((16, 8), dtype=np.float32))
            data = cap.arrays(reply, n)
            cache[mode, n] = data
            return data

    return sample
