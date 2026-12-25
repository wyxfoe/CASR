from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from uni_eval_gates import best_within, gate_masks, relative_rotation, spans


def test_pose_is_simultaneous_strict_and_axiswise():
    # A planar radial error > 20 mm is permitted when both local coordinates pass.
    g = dict(goal_x_mm=np.array([17., 20., 1., 1., 17.]),
             goal_y_mm=np.array([17., 0., 0., -20., 17.]),
             goal_z_mm=np.array([10., 5., -9., -10., -9.]),
             goal_cos=np.array([1., 1., .965, 1., 1.]),
             goal_xy_ok=[True, False, True, False, True],
             goal_ok=[False, False, False, False, True],
             other_xy_ok=np.zeros(5, bool), other_ok=np.zeros(5, bool))
    masks, xy, height = gate_masks(g)
    assert spans(masks["pose"]) == "4"
    assert spans(masks["xy"]) == "0 2 4"
    assert spans(masks["z"]) == "1-2 4"
    assert best_within(height, masks["xy"] & masks["cos"]) == (4, 9.)
    assert best_within(xy, masks["z"] & masks["cos"]) == (4, 17.)
    assert best_within(xy, masks["other_pose"]) == (None, None)
    assert spans([False, False]) == ""
    assert spans([True, True, True]) == "0-2"


def test_hand_relative_rotation_ignores_common_motion_and_quaternion_sign():
    q = np.sqrt(.5)
    ee = np.array([[0., 0., 0., 1., 0., 0., 0.], [0., 0., 0., q, 0., 0., q]])
    item = ee.copy()
    item[1, 3:] *= -1
    np.testing.assert_allclose(relative_rotation(ee, item), 0., atol=1e-5)
    item[1] = item[0]
    np.testing.assert_allclose(relative_rotation(ee, item), [0, 90], atol=1e-5)
