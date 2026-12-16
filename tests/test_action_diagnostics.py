"""Regression tests for the paired, raw-unit probes and the sampler replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.action_diagnostics import EpisodeBootstrap, error_report, window_errors, window_metadata
from scripts.eval_baselines import collect_numeric, probe, replay_training
from scripts.train_policy import batches, episode_groups
from tacloop.data import EpisodeDataset
from tacloop.normalization import proprio_features


def test_episode_bootstrap_preserves_repeats_and_the_mean_being_estimated():
    episodes = ["a", "a", "b", "c", "c", "c"]
    x = np.array([2., 3., 10., -3., 8., 4.])
    boot = EpisodeBootstrap(episodes, n=100, seed=11)
    draws = np.random.default_rng(11).integers(0, 3, size=(100, 3))
    data = [x[:2], x[2:3], x[3:]]
    expected = [np.concatenate([data[i] for i in draw]).mean() for draw in draws]
    macro = [np.mean([data[i].mean() for i in draw]) for draw in draws]
    assert any(len(set(draw)) < 3 for draw in draws)
    np.testing.assert_allclose(boot.means(x), expected)
    np.testing.assert_allclose(boot.means(x, equal_episodes=True), macro)
    assert boot.paired(x, x)["ci95"] == [0., 0.]
    np.testing.assert_allclose(boot.paired(x + 2, x)["ci95"], [2, 2])


def test_replay_preserves_tails_and_epoch_order():
    ds = SimpleNamespace(samples=[(ep, t) for ep, n in zip("abc", (2, 5, 8)) for t in range(n)],
                         sample=lambda i, *, load_cams: i)
    indices = list(range(len(ds.samples)))
    groups = episode_groups(ds, indices)
    stream = [batch.tolist() for epoch in range(2)
              for batch in batches(ds, groups, 3, shuffle=True, generator=torch.Generator().manual_seed(4 + epoch))]
    for n in (1, 3, 6, 7, 12):
        replay, stats = replay_training(ds, indices, n, 3, 4)
        assert replay == sum(stream[:n], [])
        assert len(replay) == stats["windows"] <= n * 3
    assert len(replay_training(ds, indices, 6, 3, 4)[0]) == 15


def test_numeric_paths_match_real_samples_and_read_no_images(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for i in range(2):
        np.savez(tmp_path / f"ep{i}.npz", timestamp=np.arange(80),
                 state=rng.normal(size=(80, 8)), pose=rng.normal(size=(80, 6)),
                 grip=rng.normal(size=80), action=rng.normal(size=(80, 8)),
                 tactile=np.zeros((80, 2, 4, 4), dtype=np.uint8))
    ds = EpisodeDataset(tmp_path)
    indices = [6, 0, 3, 6, 8]
    expected = [ds.sample(i, load_cams=False) for i in indices]
    ds.close()
    monkeypatch.setattr(ds, "sample", lambda *args: pytest.fail("numeric path read an image"))
    x, y, now = collect_numeric(ds, indices)
    np.testing.assert_allclose(x, proprio_features(torch.stack([s["proprio"] for s in expected])).numpy())
    np.testing.assert_array_equal(y, np.stack([s["action"].numpy() for s in expected]))
    np.testing.assert_array_equal(now, np.stack([s["action_now"].numpy() for s in expected]))


def test_probe_independent_of_other_held_out_inputs_and_group_means():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(20, 8)), rng.normal(size=(20, 16, 8))
    pred = probe(x, y, x[:2])
    np.testing.assert_allclose(pred[0], probe(x, y, np.stack([x[0], x[1] * 1e6]))[0])
    target = np.zeros((3, 16, 8))
    shifts = np.ones_like(target)
    shifts[:, :, 7] = 3
    err = window_errors(shifts, target)
    zero = window_errors(target, target)
    scores = error_report(err, EpisodeBootstrap(["a", "a", "b"]), hold=zero)
    for row in scores.values():
        assert row["joints"]["rmse"] == 1 and row["gripper"]["rmse"] == 3
        assert row["all"]["mse"] == 2
        assert row["all"]["vs_hold"]["gain_mse"] == -2
    with pytest.raises(ValueError):
        window_metadata([("a", 1)] * 3, target, target[:, 0])
