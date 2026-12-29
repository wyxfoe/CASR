"""Checks for recovered ACT clocks, eligibility and missing archive handling."""
import zipfile

import numpy as np
import pytest

from paper_nf.A.legacy import aggregate, current_frame, finish, pads, rows, table
from tacmind_rollout import checksum, read


def test_reconstruction_does_not_impute_pad_at_request():
    force = np.zeros((18, 5, 2, 3, 3), np.float32)
    z = {"gel_force_w": force, "case_force_w": force}
    images = np.zeros((18, 2, 28, 16), np.uint8)
    images[13:15, 1] = 99
    events = [dict(read_request_t=16, touch_side="right"), dict(read_request_t=None)]
    current_frame(events, z, images)
    assert [r["same_pad_active_at_request"] for r in events] == [0, None]
    images[16, 1] = 99
    current_frame(events, z, images)
    assert events[0]["same_pad_active_at_request"] == 1
    current_frame(events[1:], z, None)
    assert events[1]["same_pad_active_at_request"] is None


def test_partial_or_mixed_seed_rejected():
    original = [dict(scene=i, queue="T1", mode="act_tactile", seed=0) for i in range(9000, 9005)]
    for bad in (original[:-1], original[::-1], [*original[:-1], dict(original[-1], seed=1)]):
        with pytest.raises(ValueError, match="five original"):
            aggregate(bad)


def test_missing_pad_frame_rejected(tmp_path):
    path = tmp_path / "empty.zip"
    with zipfile.ZipFile(path, "x"):
        pass
    with pytest.raises(ValueError, match="pad frame"):
        pads(path, 1)


def test_no_unknown_as_zero_or_overwrite(tmp_path):
    path = tmp_path / "table.csv"
    data = [dict(scene=9000, read=None, success=0)]
    table(path, data)
    assert rows(path) == [dict(scene="9000", read="", success="0")]
    with pytest.raises(FileExistsError):
        table(path, data)
    finish(tmp_path)
    assert read(tmp_path / "READY")["SHA256SUMS"] == checksum(tmp_path / "SHA256SUMS")
