"""Test control indexing, sustained loss and simultaneous placement gates."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from ovtm_audit_signals import overlap
from ovtm_audit_sort import gates, handling


def test_overlap_excludes_dp_shift_and_short_chunks():
    blocks = np.zeros((2, 16, 8))
    blocks[0, 9, 0], blocks[1, 1, 0] = .3, .301
    assert overlap(blocks[:, 1:], 8, 9)[8] == pytest.approx(1.)
    assert np.isnan(overlap(blocks[:, :4], 4, 5)).all()


def test_placement_and_retraction_must_coincide():
    d = dict(xyz=np.tile([.45, .08, .0095], (3, 1)), ee=np.zeros((3, 3)),
             quat=np.tile([0., 0., 0., 1.], (3, 1)), state=np.zeros((3, 8)))
    m = dict(goal=[.45, .08, .002], other_goal=[.45, -.08, .002],
             n=2, arm="query", seed=7800, success=False)
    d["ee"][1, 2], d["state"][2, 7] = .23, .03
    _, ready, _, _, _ = gates(d, m)
    assert list(ready) == [False, False, True]
    d["ee"][2, 2] = .23
    with pytest.raises(ValueError):
        gates(d, m)
    gates(d, dict(m, success=True))


def test_drift_before_pad_loss_is_not_forced():
    d = dict(xyz=np.zeros((50, 3)), ee=np.zeros((50, 3)), state=np.zeros((50, 8)),
             pad_step=np.arange(50), tick=np.arange(50), contact_vertices=np.zeros((50, 2)),
             goal_xy_mm=np.zeros(2))
    cmd = np.full(49, 3.)
    cmd[20:] = 4.
    for start in (25, 35):
        d["xyz"][:, 2] = .04
        d["xyz"][start:, 2] -= .004
        info, _, _ = handling(d, 14, 30, 0, cmd)
        assert info["open_050_s"] == 20/120
        assert info["down_3_s"] == start/120
        assert info["drift_3_pad_clock_s"] == start/120


def test_projected_gate_requires_concurrent_placement():
    from ovtm_audit_sort import direction_and_height, flange
    q = np.zeros((6, 8))
    p = flange(q)
    d = dict(state=q, ee=p, sent=q[:-1], xyz=np.zeros_like(p))
    ready = np.array([0, 1, 1, 0, 1, 1], bool)
    stats, _ = direction_and_height(d, ready, p[1, 2]-.001, None, 1)
    assert stats["cmd_above_gate_longest_s"] == 1/120
    assert stats["cmd_above_gate_total_s"] == 2/120
    assert stats["cmd_ready_margin_mm"] == pytest.approx(1.)
    d["ee"][2, 1] -= .0001
    with pytest.raises(ValueError):
        direction_and_height(d, ready, 0, None, 1)
