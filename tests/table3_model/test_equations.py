"""Single-read tests hold H, current memory and past memory fixed."""
from contextlib import ExitStack

import pytest
import torch

from tacloop.adaptive_readout import AdaptiveReadout
from .reference import PARENTS, ROWS, VISION, readout


@pytest.fixture
def inputs():
    def tokens(n):
        return torch.randn(3, n, 512, requires_grad=True, dtype=torch.float64)

    h, touch = tokens(16), tokens(16)
    m0, past = tokens(32), tokens(64)
    with torch.no_grad():
        past[1].fill_(torch.nan)
    return h, touch, (m0, past, torch.tensor([True, False, True]))


@pytest.mark.parametrize("row", ROWS)
def test_readout_against_explicit_softmax_and_gradients(row, inputs, activate):
    h, z, (m0, past, valid) = inputs
    touch = None if row in VISION else z
    read = AdaptiveReadout(PARENTS.get(row, row), **({"ablation": row} if row in PARENTS else {}))
    read.double()
    assert not any(hasattr(read, name) for name in ("attn_f", "gate_f", "instant"))
    assert hasattr(read, "attn_q") == (touch is not None)
    assert hasattr(read, "gate_q") == (touch is not None)
    activate(read)
    obs = read.observer = {}
    calls = {}

    def capture(name):
        def save(module, args, output):
            assert name not in calls
            calls[name] = (args, output)
        return save

    with ExitStack() as hooks:
        for name in ("attn_cur", "attn_hist", "attn_q", "norm_q"):
            if hasattr(read, name):
                hooks.enter_context(getattr(read, name).register_forward_hook(capture(name)))
        delta = read(h, (touch, None), (m0, past, valid))
    assert calls["attn_hist"][0][0] is obs["q"]
    assert calls["attn_hist"][1] is obs["r"]
    assert calls["attn_cur"][1] is obs["c"]
    assert not {"gf", "a", "f", "route_f"}.intersection(obs)
    assert torch.equal(obs["valid"], valid)
    assert torch.equal(obs["y"][~valid], obs["c"][~valid])
    assert torch.isfinite(obs["r"]).all()
    assert obs["gh"].std(dim=1).min() > 0
    if touch is None:
        assert not {"z", "z_summary", "u", "gq", "route_q"}.intersection(obs)
    else:
        q_args, u0 = calls["attn_q"]
        shared = row == "NF_SHARED"
        selector = obs["x"].mean(1, keepdim=True) if shared else obs["x"]
        assert torch.equal(q_args[0], selector)
        assert q_args[1].shape == (3, 16, 512)
        assert u0.shape == (3, 1 if shared else 16, 512)
        assert torch.equal(obs["u"], u0.expand_as(h))
        assert torch.equal(obs["route_q"], obs["u"])
        assert obs["gq"].std(dim=1).min() > 0
        if shared:
            assert not torch.equal(u0[0], u0[2])
            assert torch.equal(obs["u"], obs["u"][:, :1].expand_as(h))
            assert obs["q"].std(dim=1).norm() > 0
        # A random cotangent avoids the zero derivative of a LayerNorm sum.
        for key in ("gh", "c", "x", "q", "r", "y"):
            (grad,) = torch.autograd.grad(obs[key], z, torch.randn_like(obs[key]),
                                          allow_unused=True, retain_graph=True)
            if key in ("gh", "c", "x") or (row == "NF_POST" and key in ("q", "r")):
                assert grad is None, key
            else:
                assert grad[valid].norm(dim=-1).min() > 0, key
                if key == "y":
                    assert grad[~valid].count_nonzero() == 0
        (one,) = torch.autograd.grad(obs["y"][0], z, torch.randn_like(obs["y"][0]),
                                     retain_graph=True)
        assert one[0].norm() > 0 and one[1:].count_nonzero() == 0

    weights = dict(read.named_parameters())
    ref = readout(weights, row, h, m0, past, valid, touch)
    for key, expected in ref.items():
        torch.testing.assert_close(obs[key], expected, atol=2e-12, rtol=2e-11, msg=key)
    assert torch.equal(delta, obs["delta"])
    args = dict(h=h, current=m0, past=past, z=z, **weights)
    cotangent = torch.randn_like(delta)
    actual = torch.autograd.grad(delta, tuple(args.values()), cotangent, allow_unused=True)
    expected = torch.autograd.grad(ref["delta"], tuple(args.values()), cotangent, allow_unused=True)
    for name, got, want in zip(args, actual, expected):
        if name == "z" and touch is None:
            assert got is want is None
            continue
        assert got is not None and torch.isfinite(got).all(), name
        torch.testing.assert_close(got, want, atol=2e-11, rtol=2e-10, msg=name)
        if name in ("past", "z"):
            assert got[~valid].count_nonzero() == 0
            assert got[valid].norm(dim=-1).min() > 0
    read.observer = None
    with torch.no_grad():
        assert torch.equal(delta, read(h, (touch, None), (m0, past, valid)))


@torch.no_grad()
def test_zero_correction_reduces_all_nf_fusions_to_the_same_visual_read(inputs, activate):
    h, z, mem = inputs
    nf = AdaptiveReadout("NF").double()
    activate(nf)
    nf.attn_q.v.weight.zero_()
    nf.attn_q.v.bias.zero_()
    nf.observer = {}
    baseline = nf(h, (z, None), mem)
    assert baseline.norm() > 0
    assert not torch.equal(nf.observer["y"][0], nf.observer["c"][0])
    for row in ("NF_SHARED", "NF_POST", "NF_CUR"):
        # Memory is held fixed here. Current input provenance is checked separately.
        read = AdaptiveReadout("NF", ablation=row).double()
        read.load_state_dict(nf.state_dict(), strict=True)
        read.observer = {}
        assert torch.equal(read(h, (z, None), mem), baseline)
        assert read.observer["u"].count_nonzero() == 0
        for name in ("x", "gq", "gh", "q", "r", "y"):
            assert torch.equal(read.observer[name], nf.observer[name]), (row, name)
