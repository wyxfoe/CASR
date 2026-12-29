import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from four_policy.audit.common import T, U
from four_policy.audit.native import CAPS, first_lift, first_stable, layout, prefix, uni_gate


@pytest.mark.parametrize("task,stride", [(U, 8), (T, 4)])
@pytest.mark.parametrize("method,start", [("act", 0), ("diffusion", 1)])
def test_effective_prefix_including_last_short_block(task, stride, method, start):
    uni = task == U
    n = stride+1
    blocks = np.arange(2*16*8).reshape(2, 16, 8)
    sent = blocks[:, start:start+stride].reshape(-1, 8)[:n].copy()
    data = {"predicted" if uni else "predicted_chunks": blocks, "target" if uni else "raw_targets": sent,
            "physical" if uni else "sim_step": np.arange(n+1)*(1+int(uni)),
            "time": np.arange(n+1)/(60 if uni else 20), "success": np.zeros(n+int(uni), bool)}
    assert prefix(data, task, method, n, False)["requests"] == 2
    sent[-1] = blocks[1, start+1]
    with pytest.raises(ValueError, match="prefix"):
        prefix(data, task, method, n, False)


def test_stability_reset_at_drift_rotation_or_recontact():
    ok = np.ones(20, bool)
    x = np.zeros((20, 3))
    rot = Rotation.identity(20)
    assert first_stable(ok, x, rot) == 10
    x[2:, 1] = .006
    assert first_stable(ok, x, rot) == 12
    rot[4:] = Rotation.from_rotvec([[.11, 0, 0]]*16)
    assert first_stable(ok, x, rot) == 14
    ok[7] = False
    assert first_stable(ok, x, rot) == 18
    ok[9] = False
    assert first_stable(ok, x, rot) is None


def test_lift_needs_three_loaded_states_in_range():
    xyz = np.zeros((7, 3))
    xyz[1:, 2] = .016
    loaded = np.ones((7, 5), dtype=bool)
    loaded[3] = False
    ee = np.zeros((7, 7))
    assert first_lift(xyz, ee, loaded) == 4
    ee[-1, 1] = .061
    assert first_lift(xyz, ee, loaded) is None


def test_univtac_pose_uses_strict_bounds_and_orientation():
    pad = np.array([0, 0, 0, 1, 0, 0, 0])
    xyz = np.array([[0, 0, .015, 1, 0, 0, 0], [.02, 0, .015, 1, 0, 0, 0],
                    [0, 0, .015, 0, 0, 1, 0]])
    assert uni_gate(xyz, pad).tolist() == [True, False, False]


def test_layout_horizontal_target_and_shift():
    points = [[.18, -.05], [.12, .08], [.06, -.05], [.05, -.24]]
    ref = {f"{obj}_{axis}_m": value for obj, point in zip(CAPS+["bowl"], points)
           for axis, value in zip("xy", point)}
    ref.update(permutation="120", target_slot="2")
    reset = dict(objects=points[:3], destination=points[3])
    assert layout(reset, ref)["target_slot"] == "2"
    reset["objects"][0][0] += .0002
    with pytest.raises(ValueError, match="layout"):
        layout(reset, ref)


def test_wrong_pad_is_a_diagnostic_even_if_goal_reached_later():
    from four_policy.audit.native import uni_stage
    data = dict(orange=np.array([[0, 0, 0, 1, 0, 0, 0]]), green=np.array([[1, 0, 0, 1, 0, 0, 0]]),
                item=np.array([[1., 0, .015, 1, 0, 0, 0]]))
    assert uni_stage(data, "orange", False)[0] == "other_pad_pose_reached"
    assert uni_stage(data, "orange", True)[0] == "success"
    data["item"][0, 0] = .9
    assert uni_stage(data, "orange", False) == ("no_valid_pad_pose", "ended_closer_to_other_pad")
