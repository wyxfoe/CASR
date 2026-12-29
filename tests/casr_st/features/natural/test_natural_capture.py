from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.casr_st.features.natural import capture, trace
from tacloop.adaptive_readout import AdaptiveReadout


@pytest.mark.parametrize("mode,n", [("V", 1), ("D", 2), ("NF", 3), ("NF", 4)])
def test_native_hook_and_issued_attention(mode, n, sample_trace):
    x = sample_trace(mode, n)
    assert x["gates"].shape == (20, 16, 3) and x["gates"][..., 2].std() > .01
    assert ("touch_out" in x) == (mode != "V")
    assert ("f" in x) == (mode == "D")
    assert not np.array_equal(x["history_q"][0], x["history_q"][-1])
    maps, errors = trace.read_maps(x, mode, n)
    for branch, tokens in trace.branches(mode).items():
        assert x[branch + "_k"].shape == x[branch + "_v"].shape == (1, tokens, 512)
        assert maps[branch].shape == (20, 8, n, tokens)
        assert errors[branch]["max_bound_fraction"] < 1
        np.testing.assert_allclose(maps[branch].sum(-1), 1, atol=1e-12, rtol=0)
    assert maps["mass"].shape == (20, 8, n, 2, 2)
    assert maps["conditional_valid"].all()
    np.testing.assert_allclose(maps["mass"][..., None, None] * maps["conditional"],
                               maps["history"].reshape(20, 8, n, 2, 2, 4, 4), atol=1e-14)
    np.testing.assert_array_equal(maps["gates"], x["gates"][:, :n])
    for k in ["query_input", "y"] + (["f"] if mode == "D" else []):
        with pytest.raises(ValueError, match="query|residual|direct"):
            trace.validate(dict(x, **{k: x[k] + 1}), mode, n)


def test_all_positions_checked_even_when_only_one_was_issued(sample_trace):
    x = sample_trace("V", 1)
    expected = {k: x[k].copy() for k in trace.OUTPUTS}
    expected["target"][-1, -1] += 1
    expected["gates"][12, 0, 2] += np.float32(.125)
    record = dict(executed=1, outputs={k: trace.fingerprint(v) for k, v in expected.items()})
    result = trace.response(x, expected, record)
    assert result["status"] == "replay_mismatch"
    assert result["differences"]["target"] == dict(exact=False, max_abs=1, issued_max_abs=0)
    assert result["differences"]["gates"]["max_abs_by_gate"]["gh"] == pytest.approx(.125)
    assert trace.response(expected, expected, record)["status"] == "exact"


def test_no_reissue_and_no_leaked_hooks():
    with pytest.raises(ValueError, match="reuse only"):
        capture.one(None, dict(mode="NF", seed=1, scene=9106), dict(t=52, executed=4),
                    None, None, None, None)
    read = AdaptiveReadout("D").eval()
    clock = torch.nn.Identity()
    with pytest.raises(ValueError, match="unexpected readout"), ExitStack() as stack:
        capture.Capture("NF").install({"casr": read, "net": clock}, stack)
    with pytest.raises(RuntimeError, match="test"), ExitStack() as stack:
        capture.Capture("D").install({"casr": read, "net": clock}, stack)
        raise RuntimeError("test")
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in read.modules())
    assert not clock._forward_pre_hooks


def test_near_zero_conditional_is_flagged():
    history = np.zeros((1, 1, 1, 64))
    history[..., 47] = 1 - 1e-15
    history[..., 2] = 1e-15
    result = trace.distributions(dict(history=history), None, None)
    assert result["conditional_valid"].reshape(-1).tolist() == [False, False, True, False]
    assert np.isnan(result["conditional"][~result["conditional_valid"]]).all()
    assert result["conditional"][0, 0, 0, 1, 0, 3, 3] == 1


@torch.inference_mode()
def test_cpu_native_factory_and_midpoint_with_and_without_hooks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    pytest.importorskip("roboverse_learn.il.utils.models.flow_net")
    import adaptive_policy as policy

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(72)
        model = policy.make_policy("NF", "recog07", 1, "cpu").eval()
        read = model["casr"]
        torch.nn.init.normal_(read.out.weight, std=.01)
        features = dict(current=torch.randn(1, 64, 1024), past=torch.randn(1, 64, 1024),
                        length=torch.tensor([31]), touch=torch.randn(1, 16, 512))
        norm = dict(cm=torch.zeros(9), cs=torch.ones(9), ym=torch.zeros(8), ys=torch.ones(8))
        state, eps = torch.randn(1, 9), torch.randn(1, 16, 8)
        spans = []

        def observe(record):
            spans.append(torch.cat([torch.full_like(record["gh"], -1), record["gq"], record["gh"]], -1))

        args = model, norm, features, state, eps, observe
        before = policy.physical(*args)
        cap = capture.Capture("NF")
        with ExitStack() as stack:
            cap.install(model, stack)
            after = policy.physical(*args)
        assert torch.equal(before, after) and torch.equal(torch.cat(spans[:20]), torch.cat(spans[20:]))
        data = cap.arrays(dict(target=after[0].numpy(), noise=eps[0].numpy(),
                               gates=torch.cat(spans[20:]).numpy()), 4)
        assert trace.read_maps(data, "NF", 4)[0]["history"].shape == (20, 8, 4, 64)
        assert read.observer is None
        policy.check_backbone(model)
