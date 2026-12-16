"""The historical state probe must be causal and independent of command labels."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.audit_state_history import state_history
from tacloop.data import DEC


def test_state_history_uses_only_the_current_and_preceding_decision(tmp_path):
    path = tmp_path / "episode.npz"
    s = np.arange(80 * 8, dtype=np.float32).reshape(80, 8)
    indices = [1, 0]
    ds = SimpleNamespace(samples=[("ep", 31), ("ep", 39)], files={"ep": path})
    np.savez(path, state=s)
    features, diagnostic = state_history(ds, indices)
    assert diagnostic is None
    t = np.array([39, 31])
    np.testing.assert_array_equal(features[:, :8], s[t])
    np.testing.assert_array_equal(features[:, 8:], s[t] - s[t - DEC])
    # Make state at t follow the command from exactly six frames earlier.
    s[40:] += 1e5
    np.savez(path, state=s, action=np.roll(s, -6, axis=0))
    same, diagnostic = state_history(ds, indices, audit=True)
    np.testing.assert_array_equal(same, features)
    assert diagnostic["joints"]["best_lag_frames"] == 6
    assert diagnostic["gripper"]["rmse"][6] == 0
    assert diagnostic["joints"]["best_per_episode_counts"][6] == 1
    ds.samples[0] = ("ep", 0)
    with pytest.raises(ValueError, match="history"):
        state_history(ds, indices)
