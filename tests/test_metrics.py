"""Audit of the evaluation metrics themselves, through the shipped code path."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_policy import summarize  # noqa: E402

H, DA, N = 16, 8, 32


def _rows(prediction, target, anchor):
    rows = {}
    for i in range(N):
        rows[("ep%03d" % i, i)] = {
            "flow": torch.zeros(H),
            "prediction": torch.as_tensor(prediction[i], dtype=torch.float64),
            "target": torch.as_tensor(target[i], dtype=torch.float64),
            "anchor": torch.as_tensor(anchor[i], dtype=torch.float64),
        }
    return rows


def _targets(seed=0, zero_mean_transitions=False):
    rng = np.random.default_rng(seed)
    if zero_mean_transitions:
        # Build from transitions that are exactly zero-mean across windows at every
        # step, so every horizon prefix has a zero-mean transition too.
        deltas = rng.normal(size=(N, H - 1, DA)) * 0.1
        deltas -= deltas.mean(axis=0, keepdims=True)
        target = np.zeros((N, H, DA))
        target[:, 0] = rng.normal(size=(N, DA))
        for k in range(1, H):
            target[:, k] = target[:, k - 1] + deltas[:, k - 1]
        return target, target[:, 0].copy()
    target = rng.normal(size=(N, H, DA)).cumsum(axis=1) * 0.1
    anchor = target[:, 0] - rng.normal(size=(N, DA)) * 0.1
    return target, anchor


def test_ground_truth_scores_perfectly():
    target, anchor = _targets()
    _, rows = summarize(_rows(target.copy(), target, anchor))
    for horizon, m in rows.items():
        assert m["action_mse"] < 1e-20, (horizon, m["action_mse"])
        assert abs(m["action_r2"] - 1.0) < 1e-9, (horizon, m["action_r2"])
        assert abs(m["delta_r2"] - 1.0) < 1e-6, (horizon, m["delta_r2"])
        if m["adjacent_diff_error"] is not None:
            assert m["adjacent_diff_error"] < 1e-20, (horizon, m["adjacent_diff_error"])


def test_hold_prediction_equals_hold_baseline():
    target, anchor = _targets()
    hold = np.repeat(anchor[:, None, :], H, axis=1)
    _, rows = summarize(_rows(hold, target, anchor))
    for horizon, m in rows.items():
        assert abs(m["delta_r2"] - m["zero_base"]) < 1e-6, (horizon, m["delta_r2"], m["zero_base"])


def test_constant_prediction_gives_nmse_one():
    target, anchor = _targets(zero_mean_transitions=True)
    constant = np.repeat(target[:, :1, :], H, axis=1)
    _, rows = summarize(_rows(constant, target, anchor))
    for horizon, m in rows.items():
        if m["adjacent_diff_nmse"] is not None:
            assert abs(m["adjacent_diff_nmse"] - 1.0) < 1e-6, (horizon, m["adjacent_diff_nmse"])


def test_adjacent_nmse_exceeds_one_when_transitions_have_mean():
    """Documents the known asymmetry: the numerator is uncentred, the denominator is not."""
    target, anchor = _targets(zero_mean_transitions=False)
    constant = np.repeat(target[:, :1, :], H, axis=1)
    _, rows = summarize(_rows(constant, target, anchor))
    m = rows[16]
    assert m["adjacent_diff_nmse"] > 1.0, m["adjacent_diff_nmse"]
