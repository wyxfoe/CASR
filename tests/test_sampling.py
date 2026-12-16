"""Orthogonal decompositions and native, singleton evaluation parity."""

import numpy as np
import pytest
import torch

from scripts.action_diagnostics import EpisodeBootstrap
from scripts.summarize_sampling import error_components, sampling_report
from scripts.eval_policy import evaluate_windows, prediction_hash, synthetic_policy
from scripts.eval_sampling import ConditionedWindows, sample_draws


def test_crossed_decomposition_separates_noise_and_shape():
    # Opposite signs across windows must not cancel. Every term has known energy.
    t = np.arange(16, dtype=float) - 7.5
    t = (t / t.std())[None, None, :, None]
    w = np.array([1., -1.])[None, :, None, None]
    z = np.tile([-1., 1.], 4)[:, None, None, None]
    target = np.zeros((2, 16, 8))
    samples = target + w + 2 * w * t + 3 * z + 4 * z * t
    samples[..., 7] = 0
    boot = EpisodeBootstrap(["ep0", "ep1"])
    stats = sampling_report(samples, target, boot)
    row = stats["components"]["joints"]
    for name, expected in dict(total=30, offset=10, within=20, mean_prediction=5, sampling=25,
                               mean_offset=1, mean_within=4, sampling_offset=9, sampling_within=16,
                               linear_trend=20, nonlinear=0).items():
        assert row[name + "_mse"] == pytest.approx(expected)
    assert row["sampling_var_ddof1"] == pytest.approx(25 * 8 / 7)
    assert row["sampling_fraction"] == pytest.approx(25 / 30)
    assert stats["components"]["gripper"]["sampling_fraction"] is None
    assert stats["mean_draw"]["chunk"]["joints"]["mse"] == pytest.approx(30)
    assert stats["ensemble"]["chunk"]["joints"]["mse"] == pytest.approx(5)


def test_single_seed_and_constant_error():
    boot = EpisodeBootstrap(["a", "b"])
    target = np.zeros((2, 16, 8))
    row = error_components(target[None] + 2, target, boot)["all"]
    assert row["offset_fraction"] == 1 and row["within_mse"] == 0
    assert row["sampling_mse"] == 0 and row["sampling_var_ddof1"] is None
    with pytest.raises(ValueError):
        error_components(target[None] + np.nan, target, boot)


def test_cached_draws_match_original_eval_and_do_not_reselect_windows():
    policy, dataset = synthetic_policy()
    device = torch.device("cpu")
    groups = {"ep000": [0, 1], "ep001": [9]}

    def condition(batch):
        return batch["tokens"], batch["memory"]

    cache = ConditionedWindows(dataset, groups, condition)
    meta, arrays = sample_draws(policy, cache, groups, [0, 1], device, None)
    assert arrays["pred"].shape == (2, 3, 16, 8)
    assert meta["episode_window_counts"] == {"ep000": 2, "ep001": 1}
    assert meta["prediction_sha256"][0] != meta["prediction_sha256"][1]
    for seed in (0, 1):
        result = evaluate_windows(policy, dataset, groups, 2, device, None, seed, condition, intervene=True)
        assert prediction_hash(result) == meta["prediction_sha256"][seed]
        for i, key in enumerate(sorted(result)):
            assert key == (arrays["episode"][i], arrays["t"][i])
            np.testing.assert_array_equal(arrays["true"][i], result[key]["target"].numpy())
            np.testing.assert_array_equal(arrays["anchor"][i], result[key]["anchor"].numpy())
            np.testing.assert_array_equal(arrays["pred"][seed, i], result[key]["prediction"].numpy())
    with pytest.raises(ValueError):
        sample_draws(policy, cache, groups, [1, 1], device, None)


def test_export_verifies_bytes_and_alignment(tmp_path):
    from scripts.action_diagnostics import save_arrays, save_json
    from scripts.summarize_sampling import check_aligned, load_draws

    policy, data = synthetic_policy()
    groups = {"ep001": [8], "ep002": [17]}
    cache = ConditionedWindows(data, groups, lambda b: (b["tokens"], b["memory"]))
    meta, arrays = sample_draws(policy, cache, groups, [0], torch.device("cpu"), None)
    mode = policy.model.read_mode
    meta["read_mode"] = mode
    save_json(tmp_path / f"{mode}.json", meta)
    save_arrays(tmp_path / f"{mode}.npz", **arrays)
    saved, fields = load_draws(tmp_path, mode)
    check_aligned(arrays, fields)
    with pytest.raises(ValueError, match="episode"):
        check_aligned(arrays, {**fields, "episode": fields["episode"][::-1]})
    with pytest.raises(FileExistsError):
        save_json(tmp_path / f"{mode}.json", meta)
    assert saved["prediction_sha256"] == meta["prediction_sha256"]
    arrays["pred"][0, 0, 0, 0] += 1
    np.savez(tmp_path / f"{mode}.npz", **arrays)
    with pytest.raises(ValueError, match="hash"):
        load_draws(tmp_path, mode)
