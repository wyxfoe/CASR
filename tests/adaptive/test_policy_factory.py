"""Factory compatibility using synthetic inputs only. No legacy hashes are rewritten."""
from pathlib import Path

import pytest
import torch

from scripts.train_policy import build_policy, load_policy
from tacloop.normalization import PROPRIO_DIM, RAW_PROPRIO_DIM
from tacloop.policy import VisuoTactileFlowPolicy


def test_legacy_call_and_strict_load_keep_native_path():
    with torch.random.fork_rng(devices=[]):
        norm = dict(proprio_mean=torch.zeros(PROPRIO_DIM), proprio_std=torch.ones(PROPRIO_DIM),
                    action_mean=torch.linspace(-0.1, 0.1, 8), action_std=torch.full((8,), 0.4))
        kwargs = dict(dim=64, heads=4, n_loops=2, fusion="hybrid", read_mode="fixed", nfe=2)
        torch.random.default_generator.manual_seed(607)
        original = VisuoTactileFlowPolicy(norm=norm, **kwargs).eval()
        torch.random.default_generator.manual_seed(607)
        inherited = build_policy(norm, kwargs).eval()
        assert type(inherited) is type(original)
        torch.testing.assert_close(original.state_dict(), inherited.state_dict(), atol=0, rtol=0)
        # Test an active legacy projection on a disposable CPU copy.
        torch.nn.init.normal_(original.model.out_proj.weight, std=.05)
        torch.nn.init.normal_(original.model.casr.out.weight, std=.05)
        ck = dict(norm=norm, policy_kwargs=kwargs, policy=original.state_dict())
        restored = load_policy(ck).eval()
        args = torch.randn(2, 16, 64), torch.randn(2, 32, 64), torch.randn(2, RAW_PROPRIO_DIM)
        noise = torch.randn(2, 16, 8)
        expected = original.sample(*args, shape=noise.clone())
        assert expected.isfinite().all() and not torch.equal(expected, original.norm.raw_action(noise))
        assert torch.equal(expected, restored.sample(*args, shape=noise.clone()))
        bad = dict(ck["policy"])
        del bad["model.out_proj.weight"]
        with pytest.raises(RuntimeError, match="Missing key"):
            load_policy(dict(ck, policy=bad))


def test_adaptive_dispatch_is_explicit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from scripts import adaptive_policy
    spec = dict(architecture="adaptive_v1", mode="Full", seed=0, task="recog07")
    with pytest.raises(ValueError, match="unexpected adaptive factory inputs"):
        build_policy({}, spec)
    with pytest.raises(ValueError, match="unexpected adaptive factory inputs"):
        build_policy(None, dict(spec, read_mode="refresh"))
    seen = []
    sentinel = object()

    def assemble(task, mode, seed):
        seen.append((task, mode, seed))
        return sentinel

    monkeypatch.setattr(adaptive_policy, "_assemble", assemble)
    assert build_policy(None, spec) is sentinel
    assert seen == [("recog07", "Full", 0)]
