import hashlib
import struct

import pytest

from four_policy.audit.common import NA, ROOT, U
from four_policy.audit.history import historical
from four_policy.audit.receipts import public
from four_policy.audit.review import match_master, recheck_noise, reset_summary


def test_all_requested_noise_seeds_enter_digest():
    k = U, "diffusion", 2, 8800
    stream = struct.pack("<II", 3368463095, 2066172333)
    fields = dict(noise_seed0="3368463095", noise_requests="2", noise_sha256=hashlib.sha256(stream).hexdigest())
    recheck_noise(k, fields, range(0, 16, 8))
    with pytest.raises(ValueError, match="noise_sha256"):
        recheck_noise(k, fields, [0, 16])


def test_master_mismatch_cannot_cancel_in_total():
    prior = historical(ROOT)
    data = [public(r) for r in prior]
    match_master(ROOT, prior, data, coverage=False)
    a = next(r for r in data if r["success"])
    b = next(r for r in data if not r["success"])
    a["success"], b["success"] = 0, 1
    with pytest.raises(ValueError, match="verdict"):
        match_master(ROOT, prior, data, coverage=False)


def test_reset_summary_only_measured_pairs():
    rows = [dict(task=U, method=m, seed=1, scene=8800, queue="U1", policy=name,
                 source_id=m, terminal_recomputed="1", initial_pose_sha256=m)
            for m, name in (("NF", "CASR"), ("act", "ACT-VT"))]
    pair = dict(task=U, queue="U1", method="CASR", control="ACT-VT", train_seed="1", scene_id="8800",
                casr_book="NF", control_book="act", boundary="post_pre_move", joint_linf_mrad="1",
                target_xyz_mm="0.1", target_rotation_mrad="1", max_object_xyz_mm="0.2")
    result = reset_summary(rows, [pair])
    assert result[1]["pairs"] == 1 and result[1]["same_recorded_pose"] == 0
    assert result[2]["pairs"] == NA
    with pytest.raises(ValueError, match="coverage"):
        reset_summary(rows, [])
    with pytest.raises(ValueError, match="distance"):
        reset_summary(rows, [dict(pair, target_xyz_mm="nan")])
