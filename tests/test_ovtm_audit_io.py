"""No external datasets or simulators required."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from ovtm_audit_inventory import roster
from ovtm_audit_io import ID, clips, first, index, sha, sparse
from ovtm_audit_reference import condition


def test_denominator_and_disjoint_repeat():
    assert len(roster()) == 196
    item = dict(group="nominal", task="dynamic/00", scene=9000, policy="query")
    assert len(index([item, {**item, "group": "diagnostic_repeat"}], *ID)) == 2
    with pytest.raises(ValueError, match="duplicate"):
        index([item, item], *ID)


def test_interrupted_contact_and_missing_time():
    assert first([1, 1, 0, 1, 1, 1], 3) == 3
    assert first([1, 0, 1], 2) is None
    assert first([1]) == 0


def test_clips_are_counted_on_original_clock():
    result = clips([0, 2, 3, 12], [-1.00005, 1.2, 2, 0], 14, 20)
    assert result["tiny_le_0p0001_n"] == 1
    assert result["clip_n"] == 3 and result["longest_clip_s"] == .1
    assert result["first_clip_s"] == 0 and result["first_gt_0p1_s"] == .1
    assert result["peak_excess"] == 1 and result["peak_raw"] == 2
    with pytest.raises(ValueError):
        clips([1, 1], [2, 2], 4, 20)


def test_sparse_one_based_arm_only_and_hash(tmp_path):
    p = tmp_path/"seed09000_clipped_actions.npz"
    raw = np.zeros((2, 8))
    raw[0, 0], raw[1, 7] = 3., -1.5
    np.savez(p, steps=[2, 4], raw_targets=raw, applied_targets=raw.clip(-1, 1))
    info = dict(clipped_steps=2, arm_steps=1, gripper_steps=1,
                max_arm_excess_rad=2., max_gripper_excess=.5, file=p.name)
    r = sparse(tmp_path, dict(steps=4, seed=9000, action_clipping=info))
    assert r["first_clip_s"] == .15 and r["first_arm_clip_s"] == .05
    with pytest.raises(ValueError):
        sha(p, "wrong")


def test_input_scaling_and_left_padding():
    x = np.zeros((10, 8), dtype="f")
    x[:, 7] = np.arange(10)*.005
    a = condition(x, True)
    np.testing.assert_array_equal(a[0, 8:], 0.)
    np.testing.assert_allclose(a[8, [7, 15, 23, 31]], [1, .125, .5, 1])
    assert a[9, 15] == 0
    y = np.column_stack((x, 2*x[:, 7]))
    b = condition(y)
    assert b.shape == (10, 36)
    np.testing.assert_allclose(b[8, -2:], [.04, .08])
