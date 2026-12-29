"""Synthetic CPU fixtures. No optimizer, local cache, simulation or device service."""
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def isolated_cpu(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    if find_spec("adaptive_policy") is None:
        monkeypatch.syspath_prepend(str(root / "scripts"))
    # As in tests/adaptive, the native DiT may live alongside the main checkout.
    for base in (root, *(p / "tac-loop/latent-A2A" for p in root.parents)):
        if (base / "roboverse_learn").is_dir():
            monkeypatch.syspath_prepend(str(base))
            break
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(704)
        yield


@pytest.fixture
def activate():
    """Open the initially closed readout on a disposable test instance only."""
    @torch.no_grad()
    def open_readout(read):
        read.out.weight.normal_(std=.018)
        read.out.bias.normal_(std=.01)
        for module in read.modules():
            # Distinct affine parameters expose accidentally shared LayerNorms.
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.uniform_(.7, 1.3)
                module.bias.normal_(std=.11)
        for name in ("gate_h", "gate_q"):
            if hasattr(read, name):
                getattr(read, name).mlp[-1].weight.normal_(std=.09)
    return open_readout
