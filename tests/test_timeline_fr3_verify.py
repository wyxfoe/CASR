from pathlib import Path

import pytest

from scripts.timeline_fr3_archive import sha
from scripts.timeline_fr3_verify import compare, verify_files, window_check


def test_receipt_rejects_changed_hash_and_paths(tmp_path):
    src = tmp_path / "record"
    src.write_text("first")
    m = {"record": sha(src)}
    verify_files(tmp_path, m)
    src.write_text("changed")
    with pytest.raises(ValueError, match="artifact mismatch"):
        verify_files(tmp_path, m)
    with pytest.raises(ValueError, match="artifact mismatch"):
        verify_files(tmp_path, {str(src.resolve()): sha(src)})
    with pytest.raises(ValueError, match="artifact mismatch"):
        verify_files(tmp_path, {str(Path("..") / "outside"): "x"})


def test_replay_fails_closed_on_missing_or_changed_field():
    compare([dict(t="13", end="")], [dict(t=13, end=None)])
    with pytest.raises(ValueError, match="record mismatch"):
        compare([dict(t="12")], [dict(t=13)])
    with pytest.raises(ValueError, match="record count changed"):
        compare([], [dict(t=13)])


def test_replay_rejects_bad_offset_and_time():
    row = dict(start=104, stop=152)
    cfg = dict(T=4, d=10, offsets=[-30, -20, -10, 0])
    win = dict(indices="[105,115,125,135]", source_times="[1,11,21,32]")
    with pytest.raises(ValueError, match="timing"):
        window_check(row, 135, cfg, list(range(48)), win, None)
    with pytest.raises(ValueError, match="bounds"):
        window_check(row, 135, cfg, list(range(48)), dict(win, indices="[105,115,125,136]"), None)
