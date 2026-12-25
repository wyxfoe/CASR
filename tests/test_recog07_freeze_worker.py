"""CPU-only contract tests. Never construct the real GPU worker or a policy."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_worker as w


@pytest.mark.parametrize("window", w.WINDOWS)
def test_production_pack_order_and_current_only(window):
    n = max(w.TICKS) + 1
    q = np.arange(n * 9, dtype="f").reshape(n, 9)
    streams = {k: np.broadcast_to((np.arange(n, dtype="u1") + i * 55)[:, None, None, None],
                                  (n, 8, 6, 3)).copy() for i, k in enumerate(
                                      ("agentview", "wristview", "gsmini_left", "gsmini_right"))}
    packets = w.packets_from_rows((q, None, streams), window)
    assert tuple(packets) == (0, 4, 52)
    for t, p in packets.items():
        w.validate_packet(window, **p)
        np.testing.assert_array_equal(p["state"], q[t])
        for i in range(2):
            np.testing.assert_array_equal(p["rgb"][:, i, 0, 0, 0], np.maximum(0, t + np.array(w.OFFSETS[window])) + 55*i)
            np.testing.assert_array_equal(p["touch"][:, i, 0, 0], np.maximum(0, t + np.arange(-31, 1)) + 55*(i+2))
        with pytest.raises(ValueError):
            w.validate_packet("R4" if window == "L16" else "L16", **p)
        with pytest.raises(ValueError):
            w.validate_packet(window, np.zeros(36, dtype="f"), p["rgb"], p["touch"])


def network(mode):
    parts = dict(net=SimpleNamespace(transformer_blocks=range(4), cond_embed=SimpleNamespace(in_features=9)),
                 casr=SimpleNamespace(fusion=mode, uses_tactile_query=mode == "query",
                                      uses_tactile_residual=mode == "parallel"))

    class Policy(dict):
        training = False

    return Policy(parts), {k: torch.ones(9 if k.startswith("c") else 8) for k in ("cm", "cs", "ym", "ys")}


@pytest.mark.parametrize("mode", w.MODES)
def test_fusion_and_dimension_guards(mode):
    model, norm = network(mode)
    w.check_network(model, norm, mode)
    with pytest.raises(ValueError):
        w.check_network(model, norm, "hybrid")
    model["net"].cond_embed.in_features = 36
    with pytest.raises(ValueError):
        w.check_network(model, norm, mode)
    model["net"].cond_embed.in_features = 9
    model["casr"].uses_tactile_query = mode != "query"
    with pytest.raises(ValueError):
        w.check_network(model, norm, mode)
    model, norm = network(mode)
    norm["cs"][0] = 0
    with pytest.raises(ValueError):
        w.check_network(model, norm, mode)


def test_latent_content_direction_and_finiteness():
    raw = torch.arange(4 * 64 * 8, dtype=torch.float32).view(4, 64, 8)
    stats = w.latent_stats(raw)
    assert len(stats) == len(stats[0]) == 2
    assert stats[0][0]["mean"] < stats[0][1]["mean"] < stats[1][0]["mean"]
    raw[0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        w.latent_stats(raw)


def test_thresholds_check_unexecuted_tail_and_gripper():
    ref = np.zeros((16, 8))
    y = ref.copy()
    y[15, 0], y[3, 7] = .005, .05
    result = w.action_error(y, ref)
    assert result["passed"] and result["prefix_arm_rad"] == 0
    y[15, 0] += 1e-9
    assert not w.action_error(y, ref)["passed"]
    y[15, 0], y[3, 7] = 0, .05001
    assert not w.action_error(y, ref)["passed"]
    y[0, 0] = np.nan
    with pytest.raises(ValueError):
        w.action_error(y, ref)


def test_relative_error_in_double_and_digest_scope(tmp_path):
    x = np.ones((64, 1024), dtype="f2")
    assert w.error(x, x)["rel_l2"] == 0.
    assert w.error(2 * x, x)["rel_l2"] == 1.
    with pytest.raises(ValueError):
        w.error(x, np.zeros_like(x))
    assert len({w.check_path(tmp_path, window, mode, sha * 64)
                for window in w.WINDOWS for mode in w.MODES for sha in ("a", "b")}) == 12
    with pytest.raises(ValueError):
        w.check_path(tmp_path, "R4", "vision", "old")
