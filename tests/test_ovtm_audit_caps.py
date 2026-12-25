from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from ovtm_audit_caps import cap_geometry, contacts, pull
from ovtm_audit_signals import panda, tcp


def test_dwell_before_grouping():
    mask = np.zeros(40, bool)
    mask[0:4] = mask[5:10] = mask[19:24] = mask[34:39] = True
    assert contacts(mask) == [(5, 24), (34, 39)]


def test_commanded_rise_without_grasp_and_open_retreat():
    fk = dict(raw=np.zeros((10, 3)), sent=np.zeros((10, 3)), actual=np.zeros((11, 3)))
    fk["raw"][4:, 2] = fk["sent"][4:, 2] = 16
    contact = np.zeros(11, bool)
    contact[2:4] = True
    result = pull(fk, np.full(10, 24), contact)
    assert result["sent"] == 4 and result["actual"] is None and result["loaded_sent"] is None
    fk["actual"][6:, 2] = 18
    result = pull(fk, np.full(10, 60), contact)
    assert result["sent"] is None and result["withdraw"] == 6
    assert pull(fk, np.zeros(10), np.zeros(11, bool))["raw"] is None


def test_cap_root_and_centre_are_different():
    objects = np.zeros((2, 1, 13))
    objects[0, 0, 3] = 1
    objects[1, 0, 3:5] = 2**-.5
    xy, z, bottom, tilt = cap_geometry({"objects": objects, "destination": np.zeros((2, 13))}, 0)
    np.testing.assert_allclose(xy, [0, 12])
    np.testing.assert_allclose(z, [12, 0], atol=1e-12)
    np.testing.assert_allclose(bottom, [0, -21.5])
    np.testing.assert_allclose(tilt, [0, 90])


def test_fk_with_constant_tool_offset_rejects_drift():
    base = np.zeros((3, 7))
    base[:, 3] = 1
    q = np.arange(21).reshape(3, 7)/20.
    p, rot = panda(q, base)
    ee = np.c_[p+rot.apply([0, 0, .225]), np.roll(rot.as_quat(), 1, axis=1)]
    z = dict(robot_base=base, joints=q, ee=ee, raw_targets=q[1:], arm_processed=q[1:])
    np.testing.assert_allclose(tcp(z)["sent"], ee[1:, :3]*1000)
    ee[-1, 2] += .001
    with pytest.raises(ValueError):
        tcp(z)
