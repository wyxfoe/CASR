"""Synthetic contact, observation and task clocks. No policy or environment."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recog07_freeze_report_events import behavior, placement, TARGET, UNKNOWN


def episode(t=36):
    n = t+1
    z = dict(joints=np.zeros((n, 9)), objects=np.zeros((n, 3, 13)),
             ee=np.zeros((n, 7)), finger_processed=np.zeros((t, 2)),
             destination=np.zeros((n, 13)), gel_force_w=np.zeros((n, 5, 2, 3, 3)),
             case_force_w=np.zeros((n, 5, 2, 3, 3)))
    z["objects"][:, :, 3] = 1
    z["objects"][:, :, 0] = [0., .12, .24]
    z["destination"][:, :4] = [.12, 0., 0., 1.]
    z["ee"][:, 3] = 1
    z["gel_force_w"][0] = 2  # initialization history
    return z


def load(z, j, a, b, side=0, part="gel"):
    z[part+"_force_w"][1:].reshape(-1, 2, 3, 3)[a-1:b, side, j, 0] = -.1


def withdraw(z, i, end, dz=.02):
    z["finger_processed"][i-1:end-1] = .03
    z["joints"][i:end, 7:] = .03
    z["ee"][i:end, 2] = dz


def measure(z, sent=None, touch=None, mode="query", omit=()):
    t = len(z["finger_processed"])
    fk = dict(actual=z["ee"][:, :3]*1000,
              sent=np.zeros((t, 3)) if sent is None else sent)
    req = {i: dict(rgb_indices=[max(0, i+k) for k in (-6, -4, -2, 0)])
           for i in range(0, t, 4) if i not in omit}
    return behavior(z, mode, fk=fk, touch=touch, requests=req)


def test_no_sustained_event_is_no_selection_not_unknown():
    z = episode()
    load(z, 0, 1, 4)
    load(z, 1, 1, 30, part="case")
    row, events, _ = measure(z)
    assert not events and row["selection"] == row["first_probe"] == "none"
    assert row["selection_target"] is None and row["rejection_den"] == 0
    assert row["correct_lift"] == 0


def test_dwell_same_object_across_sides_and_gap():
    z = episode()
    load(z, 0, 1, 3)
    load(z, 0, 4, 5, side=1)
    load(z, 0, 15, 19)
    load(z, 0, 30, 34)  # 10 absent ticks, new force run but no withdrawal
    row, events, _ = measure(z)
    assert row["probes"] == 1 and row["repeated_den"] == 0
    assert events[0]["force_intervals"] == "[[1,19],[30,34]]"
    assert events[0]["confirm_tick"] == 5
    assert events[0]["gel_ticks"] == 15


@pytest.mark.parametrize("gap,actual,cmd,high,withdrawn", [
    (3, .03, .03, .02, True), (2, .03, .03, .02, False),
    (3, .02, .03, .02, False), (3, .03, .02, .02, False), (3, .03, .03, .01, False),
])
def test_same_cap_returns_only_after_confirmed_withdrawal(gap, actual, cmd, high, withdrawn):
    z = episode()
    load(z, 0, 1, 5)
    withdraw(z, 2, 2+gap, high)
    z["finger_processed"][1:1+gap] = cmd
    z["joints"][2:2+gap, 7:] = actual
    load(z, 0, 36, 50)
    row, events, _ = measure(z)
    assert row["probes"] == 1+withdrawn
    assert row["repeated_num"] == row["repeated_den"] == int(withdrawn)
    assert row["rejection_num"] == int(withdrawn) and row["reexploration_num"] == 0
    if withdrawn:
        assert events[0]["withdrawal_confirm_i"] == 4
        assert events[0]["withdrawal_request_t"] == 0


def test_complete_tail_without_reprobe_counts_against_reexploration():
    z = episode()
    load(z, 2, 11, 17)
    withdraw(z, 5, 9)
    row, events, _ = measure(z)
    assert row["reexploration_den"] == 1 and events[0]["reexploration"] == 0
    assert row["repeated_den"] == 0
    assert row["first_rejection_i"] == 5 and row["first_rejection_request_t"] == 4


def test_delayed_return_counts_even_after_intermediate_probe():
    z = episode()
    load(z, 0, 1, 5)
    withdraw(z, 3, 6)
    load(z, 1, 61, 67)
    z["ee"][6:10, 0] = [.04, .07, .09, .11]
    z["ee"][10:16, 0] = .12
    withdraw(z, 16, 19)
    load(z, 0, 121, 130)
    sent = np.zeros((36, 3))
    sent[6:9, 0] = [.075*1000, 100, 120]
    row, e, _ = measure(z, sent)
    assert row["first_next_motion_t"] == 6 and row["first_next_motion_request_t"] == 4
    assert row["first_next_motion_rgb_indices"] == "[0,0,2,4]"
    assert row["repeated_den"] == 2 and row["repeated_num"] == 1
    assert row["reexploration_den"] == row["reexploration_num"] == 1
    assert e[1]["rejection"] is None


def test_commanded_pull_is_selection_but_not_lift():
    z = episode()
    load(z, 0, 11, 30)
    sent = np.zeros((36, 3))
    sent[4:7, 2] = 16
    row, _, _ = measure(z, sent)
    assert row["selection"] == "cap_smooth" and row["selection_t"] == 4
    assert row["correct_lift"] == 0
    z["finger_processed"][5] = .03
    assert measure(z, sent)[0]["selection"] == "none"


def test_first_wrong_lift_and_later_correct_physical_lift():
    z = episode()
    load(z, 0, 6, 35)
    z["objects"][4:7, 0, 2] = .02
    withdraw(z, 9, 12)
    load(z, 1, 81, 101)
    z["ee"][17:, 0] = .12
    z["objects"][18:21, 1, 2] = .02
    row, e, _ = measure(z)
    assert row["selection"] == "cap_smooth" and row["selection_target"] == 0
    assert row["correct_lift"] == 1 and row["target_lift_i"] == 18
    assert e[0]["rejection"] == 0 and e[0]["withdrawal_i"] == 9


def test_tilt_cannot_silently_become_a_confirmed_bottom_lift():
    z = episode()
    load(z, 1, 1, 35)
    z["ee"][1:, 0] = .12
    z["objects"][2:5, 1, 2] = .02
    z["objects"][2:5, 1, 3:7] = np.array([1, 1, 0, 0])/np.sqrt(2)
    row, _, _ = measure(z)
    assert row["correct_lift"] == 1 and row["target_bottom_lift_i"] is None


def test_ambiguous_overlapping_contacts_and_case_lift():
    z = episode()
    load(z, 0, 6, 10)
    load(z, 1, 6, 20)
    row, e, _ = measure(z)
    assert row["selection"] == row["first_probe"] == "unknown"
    assert e[0]["rejection"] == UNKNOWN and row["rejection_unknown"] == 1
    z = episode()
    load(z, 1, 6, 20, part="case")
    z["ee"][2:5, 0] = .12
    z["objects"][2:5, 1, 2] = .018
    row, e, _ = measure(z)
    assert not e and row["selection"] == TARGET and row["correct_lift"] == 1


def test_two_new_image_frames_and_actual_request_required():
    z = episode()
    z["gel_force_w"][0] = 0
    load(z, 0, 79, 100)
    touch = np.zeros((37, 2, 28, 16), "u1")
    touch[16:20, 0] = 5
    row, e, _ = measure(z, touch=touch)
    assert e[0]["confirm_tick"] == 83 and row["first_read_request_t"] == 20
    assert row["first_fusion_read_t"] == 20
    assert measure(z, touch=touch, mode="vision")[0]["first_fusion_read_t"] is None
    assert measure(z, touch=touch, omit=(20,))[0]["first_read_request_t"] is None
    touch[16:] = 0
    touch[12:19] = 7
    assert measure(z, touch=touch)[0]["first_read_request_t"] is None
    touch[:] = 0
    touch[16:18, 1] = 7
    assert measure(z, touch=touch)[0]["first_read_request_t"] is None


def test_geometry_last_force_tick_and_ten_stable_intervals():
    z = episode(13)
    load(z, 1, 5, 10)
    load(z, 1, 11, 14, part="case")  # no force at tick 15
    goals = [dict(target_released=(i >= 3), success=(i == 13)) for i in range(1, 14)]
    result, mismatch = placement(z, goals, 1)
    assert not any(mismatch.values()) and result["placement"] == 1
    assert result["released_i"] == 3 and result["stable_i"] == 13
    assert placement(z, goals, None)[0]["placement"] is None
    z["objects"][5:, 1, 0] += .006
    assert placement(z, goals, 1)[1]["stable"] == [13]
    z["objects"][6:, 2, 0] = .12  # decoy in bowl
    assert placement(z, goals, 1)[1]["geometry"] == list(range(6, 14))
