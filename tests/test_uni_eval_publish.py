from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tacmind_rollout import checksum
from uni_eval_publish import video


def test_index_binds_digest_clock_and_terminal_frame(tmp_path):
    f = tmp_path / "test.mp4"
    f.write_bytes(b"test-only")
    v = dict(sha256=checksum(f), codec_name="h264", pix_fmt="yuv420p", avg_frame_rate="60/1",
             nb_frames="41", decoded=41, black=[], flat_count=0, width=1280, height=820, duration="0.683333")
    assert video(tmp_path, f.name, v, "parallel", 8801, 41, 60)["frames"] == 41
    for frames, fps in [(40, 60), (41, 15)]:
        with pytest.raises(ValueError):
            video(tmp_path, f.name, v, "parallel", 8801, frames, fps)
    f.write_bytes(b"modified")
    with pytest.raises(ValueError):
        video(tmp_path, f.name, v, "parallel", 8801, 41, 60)
