"""Changing integration steps must preserve the read mode, loops, and noise pairing."""

import numpy as np
import pytest
import torch

from scripts.check_solver import paired_comparison
from scripts.eval_policy import synthetic_policy
from scripts.eval_sampling import ConditionedWindows, sample_draws


def test_solver_comparison_is_paired_and_does_not_change_k():
    policy, dataset = synthetic_policy()
    groups = {"ep000": [0, 1], "ep001": [9]}
    cached = ConditionedWindows(dataset, groups, lambda b: (b["tokens"], b["memory"]))
    seeds = [0, 1]
    calls = []
    handle = policy.model.register_forward_hook(lambda *_: calls.append(1))
    try:
        a, x = sample_draws(policy, cached, groups, seeds, torch.device("cpu"), None)
        assert len(calls) == 3 * len(seeds) * (1 + 2 * 3)  # one loss and two calls per step
        calls.clear()
        policy.nfe *= 2
        b, y = sample_draws(policy, cached, groups, seeds, torch.device("cpu"), None)
        assert len(calls) == 3 * len(seeds) * (1 + 2 * 6)
    finally:
        handle.remove()
    assert policy.model.n_loops == 4 and policy.model.read_mode == "refresh"
    assert a["first_flow_mse"] == b["first_flow_mse"]
    assert a["prediction_sha256"] != b["prediction_sha256"]
    paired = paired_comparison(x, y)
    p, q = x["pred"].astype(float), y["pred"].astype(float)
    delta = np.sqrt(np.mean((p - q) ** 2))
    gain = np.mean((p - x["true"]) ** 2) - np.mean((q - y["true"]) ** 2)
    assert paired["paired_prediction_rmse"]["chunk"]["all"] == pytest.approx(delta)
    assert paired["mse_gain"]["mean_draw"]["chunk"]["all"]["gain_mse"] == pytest.approx(gain)
    with pytest.raises(ValueError, match="sampler_seeds"):
        paired_comparison(x, {**y, "sampler_seeds": y["sampler_seeds"][::-1]})
