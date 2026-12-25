"""Synthetic command and receipt checks. No external data or simulation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recog07_freeze_report_scale import derive, initial_check, manifest, movement


def test_differences_do_not_cross_episode_boundaries():
    x = np.zeros((3, 7))
    x[1:, :2] = [.003, .004]
    y = np.ones((2, 7))
    y[1, 2] += .00125
    out = derive([(1, x), (2, y)])
    assert out["episodes"] == 2 and out["adjacent_pairs"] == 3
    assert out["axis_limit_mrad"] == [3, 4, 2, 0, 0, 0, 0]
    assert out["l2_limit_mrad"] == 5
    assert out["maxima_locations_axis_then_l2"][-1] == {"seed": 1, "t": 1}


def test_manifest_pin_before_payload(tmp_path):
    (tmp_path / "verified.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected verified"):
        manifest(tmp_path)


def test_post_state_index_and_separate_opening():
    arm = np.zeros((5, 7))
    arm[:, 0] = np.arange(1, 6) * .01
    g = np.full((5, 2), .01)
    q = np.zeros((6, 9))
    q[1:, :7] = arm + .001
    q[1:, 7:] = [.008, .014]
    result = movement(arm, g, q)
    assert result["arm_mae_mrad"] == pytest.approx(1)
    assert result["finger_mae_mm"] == pytest.approx(3)
    assert result["opening_mae_mm"] == pytest.approx(2)
    assert result["continuous"] and result["first_jump_t"] is None


@pytest.mark.parametrize("t,increment,ok", [
    (0, [.037], True), (0, [.03701], False), (4, [.038], False),
    (1, [.036, .069, .037, .061], False), (2, [.036, .069, .037], True),
])
def test_axis_l2_initial_and_replan_boundary(t, increment, ok):
    u = np.zeros((5, 7))
    u[t:, :len(increment)] = increment
    result = movement(u, np.zeros((5, 2)), np.zeros((6, 9)))
    assert bool(result["continuous"]) == ok
    assert result["first_jump_t"] == (None if ok else t)


def test_missing_terminal_or_nan_is_not_a_failed_episode():
    u = np.zeros((3, 7))
    with pytest.raises(ValueError):
        movement(u, np.zeros((3, 2)), np.zeros((3, 9)))
    u[1, 2] = np.nan
    with pytest.raises(ValueError):
        movement(u, np.zeros((3, 2)), np.zeros((4, 9)))


def test_initial_check_only_uses_first_pair_and_detects_joint_norm():
    a = np.zeros((3, 7))
    a[2] = 100  # after the first command
    b = a.copy()
    b[1, :4] = [.036, .069, .037, .061]
    c = a.copy()
    c[1, 4] = .017
    report = initial_check([(15, a), (16, b), (17, c)])
    assert report["violations"] == [16, 17]
    assert report["initial"]["adjacent_pairs"] == 3
    assert report["initial"]["axis_max_mrad"][4] == 17
