"""Motion, physical time and scoring checks for the read-only comparison."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from uni_state_compare import aggregate, events, geometry, motion, recovery, timing
from verify_fm_campaign import qualify


def trajectory(n=40):
    u = np.zeros((n, 8))
    q = np.zeros((n+1, 9))
    p = np.zeros(((n+7)//8, 16, 8))
    return dict(target=u, predicted=p, q=q)


def test_signed_ninth_and_tracking_units():
    z = trajectory()
    z["predicted"][0, 7:9, 3] = [.007, .011]
    z["predicted"][1, 0, 3] = .027
    z["predicted"][0, 8, 7] = .006003
    z["predicted"][1, 0, 7] = .006
    z["target"] = z["predicted"][:, :8].reshape(-1, 8).copy()
    z["q"][8:10, 3] = [.006, .024]
    z["q"][9, 7:] = [.005998, .006001]
    summary, boundaries, signed, steps = motion(z)
    assert len(boundaries) == 4 and len(signed) == 32
    assert summary["second_rewrite_worst_joint"] == 4
    assert summary["second_rewrite_mrad"] == pytest.approx(16)
    assert summary["second_cmd_jump_mrad"] == pytest.approx(20)
    assert summary["second_target_pre_mrad"] == pytest.approx(21)
    assert summary["second_rewrite_finger_um"] == pytest.approx(-3)
    assert steps[8]["tracking_mae_mrad"] == pytest.approx(3/7)
    assert steps[8]["f1_tracking_um"] == pytest.approx(2)
    assert steps[8]["f2_tracking_um"] == pytest.approx(1)
    assert signed[3]["post_minus_sent"] == pytest.approx(-3)
    assert signed[7]["unit"] == "um"
    z["target"][8, 3] += .01
    with pytest.raises(AssertionError):
        motion(z)


def test_criterion_edges_relapse_and_recovery():
    bound = dict(second_rewrite_mrad=20, second_cmd_jump_mrad=25, second_block_mae_mrad=1,
                 later_rewrite_gt50=0, boundary_jump_max_mrad=50, within_jump_max_mrad=50,
                 peak_post_step_mae_mrad=5, all_mae_mrad=1.1)
    assert qualify(bound)["strict_all"] == 1
    for k, v in bound.items():
        assert qualify(dict(bound, **{k: v+.001}))["strict_all"] == 0
    z = trajectory(42)
    z["predicted"][2, 8, 5] = -.09
    z["q"][25, :7] = .006
    z["q"][35, :7] = .01
    summary = motion(z)[0]
    assert summary["strict_second"] == 1
    assert summary["strict_all"] == 0 and summary["relapse"] == 1
    assert summary["max_rewrite_t"] == summary["first_alarm_t"] == 24
    assert summary["recovery_start_t"] == 25
    assert summary["after_recovery_alarm_t"] == 34
    assert recovery(0, np.zeros(8), np.zeros(8)) is None
    assert recovery(0, np.zeros(9), np.zeros(9)) == 1
    assert motion(trajectory())[0]["max_rewrite_t"] == 8
    assert motion(trajectory())[0]["strict_all"] == 1


def test_pose_checks_orientation_physical_contact_and_record_end():
    n = 32
    pose = np.tile([0., 0., .015, 1., 0., 0., 0.], (n+1, 1))
    a = dict(orange=pose.copy(), green=pose.copy(), ee=pose.copy(), item=pose.copy(),
             success=np.zeros(n+1, bool))
    a["orange"][:, 1:3] = [-.08, 0.]
    a["green"][:, 1:3] = [.08, 0.]
    a["item"][:, 1] = np.linspace(0, .08, n+1)
    a["ee"][:, 1] = a["item"][:, 1]
    a["item"][25:30, 3:] = [0, 1, 0, 0]
    press = np.ones((n+1, 2))
    press[5, 0] = 0
    result, pos = geometry(a, "orange", press)
    assert result["prefix_goal_projection_mm"] == pytest.approx(-20)
    assert result["first_nonbilateral"] == 5 and result["bilateral_states"] == n
    assert result["other_pose_first"] == 30 and result["first_xy"] is None
    assert result["max_item_ee_drift_mm"] == 0
    assert geometry(a, "orange", None)[0]["bilateral_states"] is None
    summary, _, _, steps = motion(trajectory(n))
    rows = events(dict(summary, steps=n, **result), pos, steps)
    assert [r["state"] for r in rows] == [0, 5, 8, 16, 24, 30, 32]
    assert rows[-1]["t"] is None and rows[-1]["tracking_mae_mrad"] is None


def test_timing_is_per_episode_and_duplicates_rejected():
    times = timing(np.array([160., 170., 210., 130.]))
    assert times["rtt_p50_ms"] == 165.
    assert times["rtt_first3_p50_ms"] == 170. and times["rtt_after3_p50_ms"] == 130.
    assert timing(np.array([1., 2.]))["rtt_after3_p50_ms"] is None
    with pytest.raises(ValueError):
        timing(np.array([1., np.inf]))
    with pytest.raises(ValueError):
        aggregate("b_s2", [dict(scene=8801)]*5)
