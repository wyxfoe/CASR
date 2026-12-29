"""Audit transformations of stored telemetry, without any simulated episode."""
from copy import deepcopy
import pytest

from scripts.casr_st.controller.reset_pairs import (
    CASES, SCENES, SEEDS, VIEW, compare, delta, summary,
)


def state():
    obj = [0., 0., .015, 1., 0., 0., 0.] + [0.]*6
    return dict(joints=[0.]*9, objects=[obj.copy() for _ in range(3)], destination=obj.copy())


def sample():
    return dict(reset=state(), initial=state(), first=dict(counter=5, noise_sha256="k",
                raw=dict.fromkeys(VIEW, "v")), receipt="r", device="test", layout={"slot": 2})


def test_quaternion_sign_and_nonpose_values():
    a, b = state(), state()
    b["objects"][1][3] = -1.
    b["objects"][1][-1] = 123.
    assert not any(delta(a, b).values())
    b["objects"][1][0] = 7.71e-7
    b["joints"][8] = .001
    b["joints"][4] = .002
    d = delta(a, b)
    assert d["object_mm"] == pytest.approx(.000771)
    assert (d["arm_mrad"], d["finger_mm"]) == (2., 1.)
    b["destination"][3] = 0.
    with pytest.raises(ValueError, match="quaternion"):
        delta(a, b)


def test_full_pair_counts_pose_mismatch_separate_from_sensor_diff():
    a, b = sample(), sample()
    b["first"]["raw"]["agentview"] = "z"
    records = [compare(c, s, x, a, b) for c in CASES for x in SCENES for s in SEEDS]
    assert len(records) == 540
    assert all(r["strict"] == 60 and not r["agentview_equal"] for r in summary(records))
    b["reset"]["objects"][0][0] = 1.e-10
    records[0] = compare("S_V", 0, 9000, a, b)
    first = summary(records)[0]
    assert first["n"] == 60 and first["strict"] == 59
    assert first["max_object_mm"] == pytest.approx(1.e-7)
    with pytest.raises(ValueError):
        summary(records[:-1])
    with pytest.raises(ValueError):
        summary(records+[deepcopy(records[0])])
    records[0]["strict"] = 1
    with pytest.raises(ValueError):
        summary(records)


def test_nonmatching_noise_or_nominal_layout_rejected():
    a, b = sample(), sample()
    b["first"]["noise_sha256"] = "j"
    with pytest.raises(ValueError, match="protocol"):
        compare("T_NF", 0, 9000, a, b)
    b = sample()
    b["layout"]["slot"] = 3
    with pytest.raises(ValueError, match="protocol"):
        compare("T_V", 0, 9000, a, b)
