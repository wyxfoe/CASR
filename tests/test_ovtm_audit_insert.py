from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from ovtm_audit_insert import approach_y, compare, descending, final_score, stability
from ovtm_audit_io import PLUG


def test_partial_receipt_has_no_inferred_time_and_keeps_sign():
    evidence = final_score(PLUG[0], {"reason": "xyz=[0.003, -0.004, -0.012], tilt=0.170rad, hand gap=0.093m"})
    assert evidence["final_radial_mm"] == 5 and evidence["final_axial_mm"] == -12
    assert evidence["miss_axial"] and evidence["miss_angle"] is None
    assert not any(key.endswith(("_t", "_s")) for key in evidence)
    dynamic = dict(radial_error_m=.003, axial_error_m=-.001, axis_alignment=.99, orientation_error_rad=.30)
    e = final_score(PLUG[1], dynamic)
    assert not (e["miss_radial"] or e["miss_axial"]) and e["miss_angle"]


def test_stability_needs_consecutive_valid_interval_and_drift_reset():
    valid = np.ones(24, bool)
    valid[0] = valid[9] = False
    xyz = np.zeros((24, 3))
    xyz[13:, 0] = 2.01
    att = Rotation.identity(len(valid))
    np.testing.assert_array_equal(np.where(stability(valid, xyz, att, False))[0], [23])
    assert np.where(stability(valid, xyz, att, True))[0][:7].tolist() == [3, 4, 5, 6, 7, 8, 12]


def test_same_depth_first_inbound_interpolates_vectors_before_norm():
    d = dict(axial=np.array([10, 8, 12, 6]), delta=np.array([[4, 0], [-4, 0], [2, 0], [2, 0]]),
             angle=np.zeros(4), local_mm=np.zeros(4), gap=np.zeros(4))
    event = descending(d, 9)
    assert event["radial_mm"] == 0 and event["time_s"] == .025 and event["axial_v_mm_s"] == -40
    assert descending(d, 4) is None


def test_command_difference_is_aligned_to_next_observation():
    ref = {k: np.zeros((9, 3)) for k in ("raw_tcp", "sent_tcp", "ee", "raw", "sent", "rigid",
                                         "plug", "desired", "process", "tracking", "shift")}
    ref["time"] = np.arange(9)
    d = {k: x.copy() for k, x in ref.items()}
    d["raw"][1:, 0] = 15
    d["tracking"][1:, 0] = -3
    d["shift"][2:, 0] = -1
    d["plug"][2:, 0] = 11
    info = compare(d, ref)
    assert info["raw_diff10_t"] == 1 and info["plug_diff10_t"] == 2
    assert d["contrib_raw"][2, 0] == 15
    d["plug"][1, 0] = 11
    with pytest.raises(AssertionError):
        compare(d, ref)


def test_moving_goal_crossing_requires_matching_direction():
    d = dict(delta=np.array([[0, 1, 0], [1, -2, 2], [3, 2, 4]]), desired_vy=np.full(3, -7),
             ee_vy=np.full(3, 71), local_mm=np.zeros(3))
    event = approach_y(d, 0)
    assert event["prior_t"] == 1 and event["dx_mm"] == 2 and event["dz_mm"] == 3
    assert event["relative_vy_mm_s"] == 80 and event["goal_vy_mm_s"] == -7
    assert approach_y(d, 3) is None
