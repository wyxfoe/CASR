"""Keep the predeclared small-data fit decision independent of other diagnostics."""

import numpy as np
import pytest

from scripts.action_diagnostics import EpisodeBootstrap
from scripts.summarize_fit import check_subset, fit_gate, require_fields


def fixture_data():
    return {"episode": np.array(["ep1", "ep1", "ep2"]), "t": np.array([31, 39, 31]),
            "true": np.zeros((3, 16, 8)), "anchor": np.ones((3, 8)),
            "pred": np.full((2, 3, 16, 8), 77.)}


def test_fit_gate_uses_first_draw_first_slot_joints_pooled_over_windows():
    data = fixture_data()
    boot = EpisodeBootstrap(data["episode"])
    data["pred"][0, :, 0, :7] = np.array([0., 0., 1.5])[:, None]
    gate = fit_gate(data, boot)
    assert gate["passed"] and gate["hold_rmse"] == 1
    assert gate["policy_rmse"] == pytest.approx(np.sqrt(.75))
    assert not gate["by_episode"]["ep2"]["passed"]
    assert gate["vs_hold"]["gain_mse"] == pytest.approx(.25)
    data["pred"][0, :, 0, :7] = 1.
    assert not fit_gate(data, boot)["passed"]  # a tie cannot pass
    data["anchor"].fill(0)
    assert fit_gate(data, boot)["ratio"] is None


def test_fit_subset_must_be_same_prediction_on_identical_keys():
    full = fixture_data()
    subset = {k: v[:, [0, 2]] if k == "pred" else v[[0, 2]] for k, v in full.items()}
    subset["pred"][1, 0] += 100
    check_subset(full, subset)
    subset["pred"][0, 0] += 1
    with pytest.raises(ValueError, match="Draw zero"):
        check_subset(full, subset)
    subset["t"][1] += 8
    with pytest.raises(ValueError, match="untrained"):
        check_subset(full, subset)
    with pytest.raises(ValueError, match="step"):
        require_fields({"step": 6000}, step=6492)
