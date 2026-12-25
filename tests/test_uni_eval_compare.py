from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from uni_eval_compare import group_for, Record, summary
from uni_eval_sync import header, sidebar


def test_historical_vision_is_a_separate_reference():
    assert group_for("vision", "S1") == "fm_single01"
    assert group_for("vision", "S0") == "control02"
    assert group_for("parallel", "S1") == "a_parallel"
    with pytest.raises(ValueError):
        group_for("vision", "S2")
    with pytest.raises(ValueError):
        summary([{"scene": s} for s in [8800, 8801, 8802, 8803, 8803]])


def test_only_recorded_times_and_coincident_events():
    r = dict(steps=40, first_alarm_t=16, recovery_after_alarm_t=20, next_alarm_t=None,
             max_rewrite_t=16, first_other_pose_state=None, nearest_goal_state=40)
    record = Record(r, {}, Path(), {}, {}, None, [])
    assert record.events() == {8: ["anchor"], 16: ["anchor", "alarm", "peak"],
                               20: ["recovered"], 24: ["anchor"], 40: ["closest", "terminal"]}
    r["steps"] = 48
    assert record.events()[48] == ["anchor", "terminal"]
    r["max_rewrite_t"] = 56
    with pytest.raises(ValueError):
        record.events()


def test_clock_sidebar_does_not_use_a_future_tracking_sample():
    z = np.zeros(9)
    g = dict(goal_mm=z, goal_z_mm=z)
    m = dict(rewrite_mrad=np.arange(8), post_mae_mrad=np.arange(8))
    pressure = np.ones((9, 2))
    frame = sidebar(g, m, pressure, 4, 8)
    m["post_mae_mrad"][4] = 200
    np.testing.assert_array_equal(frame, sidebar(g, m, pressure, 4, 8))
    m["post_mae_mrad"][3] = 200
    assert not np.array_equal(frame, sidebar(g, m, pressure, 4, 8))
    assert sidebar(g, m, pressure, 8, 8).shape == (270, 160, 3)
    assert header(8801, "rough", "orange", 8, 40, 60).shape == (85, 1280, 3)
