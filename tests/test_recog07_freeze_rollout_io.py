"""CPU only. The fixture contains four synthetic, differently colored byte streams."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_rollout_io as io
import recog07_freeze_rollout_static as static


def pixels(i):
    return {k: np.full(io.SHAPES[k], i + n * 30, dtype=np.uint8) for n, k in enumerate(io.SENSORS)}


def record(d):
    writer = io.RawWriter(d)
    try:
        for t in range(6):
            writer.append(t, t + 5, pixels(t))
    finally:
        writer.close()
    return writer.index(9004, 5)


def test_roundtrip_and_no_overwrite(tmp_path):
    rows = record(tmp_path)
    assert [r["request_t"] for r in rows] == [0, 0, 0, 0, 4, None]
    arrays = io.check_frames(tmp_path, rows, 9004, 5, 5)
    for t in range(6):
        for k, x in pixels(t).items():
            np.testing.assert_array_equal(arrays[k][t], x)
    with pytest.raises(FileExistsError):
        io.RawWriter(tmp_path)
    f = tmp_path / "frames.json"
    io.publish(f, rows)
    with pytest.raises(FileExistsError):
        io.publish(f, [])
    assert json.loads(f.read_text()) == rows
    assert len(io.hashes(tmp_path)) == 5


@pytest.mark.parametrize("change", ["clock", "scene", "missing", "bytes", "shape", "request"])
def test_incomplete_stream_is_rejected(tmp_path, change):
    rows = record(tmp_path)
    if change == "clock":
        rows[1]["sim_step"] += 1
    elif change == "scene":
        rows[3]["scene_seed"] = 9003
    elif change == "missing":
        rows.pop()
    elif change == "request":
        rows[-1]["request_t"] = 4
    else:
        with (tmp_path / "raw" / "gsmini_right.rgb").open("r+b") as f:
            if change == "bytes":
                f.write(b"\xff")
            else:
                f.truncate(5)
    with pytest.raises(ValueError):
        io.check_frames(tmp_path, rows, 9004, 5, 5)


def test_window_and_partial_frame_rejected(tmp_path):
    writer = io.RawWriter(tmp_path)
    try:
        with pytest.raises(ValueError):
            writer.append(1, 5, pixels(1))
        with pytest.raises(ValueError):
            writer.append(0, 5, {**pixels(0), "wristview": np.zeros((256, 256, 3), dtype="u1")})
        assert not writer.frames
    finally:
        writer.close()


def test_immutable_file_on_interruption(tmp_path):
    with pytest.raises(InterruptedError):
        with io.atomic_file(tmp_path / "completed.json") as f:
            f.write(b"partial")
            raise InterruptedError
    assert not list(tmp_path.iterdir())


def test_static_rejects_changed_upstream_without_importing_kit(tmp_path):
    base = tmp_path / "TacMind"
    base.mkdir()
    (base / "UPSTREAM").write_text(static.UPSTREAM)
    with pytest.raises(ValueError, match="evaluator"):
        static.official_source(tmp_path)
