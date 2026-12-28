"""CPU-only fixtures for separately synchronized media. No source archive writes by the auditor."""
from fractions import Fraction
import json

import numpy as np
import pytest

from adaptive_audit.core import Evidence, TM, sha
from adaptive_audit.media import read_score, verify_video


def test_separate_score_and_conflicting_copy(tmp_path):
    roll, media = tmp_path/"rollout", tmp_path/"media"
    roll.mkdir()
    media.mkdir()
    ev = Evidence(roll)
    assert read_score(ev, media) == (None, None)
    (media/"score.json").write_text('{"steps":10}')
    assert read_score(ev, media) == ({"steps": 10}, "media")
    assert not list(roll.iterdir())
    (roll/"score.json").write_text('{"steps":11}')
    assert read_score(ev, None) == ({"steps": 11}, "rollout")
    with pytest.raises(ValueError, match="different scores"):
        read_score(ev, media)


def test_decode_clock_and_hash(tmp_path):
    av = pytest.importorskip("av")
    media = tmp_path/"media"
    media.mkdir()
    ev = Evidence(tmp_path)
    p = media/"video.mp4"
    row = dict(task=TM, video_frames=4)
    assert verify_video(ev, media, row) == "remote_receipt"
    with av.open(str(p), "w") as out:
        stream = out.add_stream("mpeg4", rate=20)
        stream.width = stream.height = 32
        stream.thread_count = 1
        for i in range(4):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 40*i, np.uint8), "rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 20)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    row["video_sha256"] = sha(p)
    assert verify_video(ev, media, row) == "decoded_local"
    with pytest.raises(ValueError, match="frame count"):
        verify_video(ev, media, dict(row, video_frames=3))
    with pytest.raises(ValueError, match="checksum"):
        verify_video(ev, media, dict(row, video_sha256="0"*64))


def test_invalid_manifest_does_not_contaminate_index(tmp_path):
    (tmp_path/"completed.json").write_text(json.dumps(dict(hashes=None)))
    ev = Evidence(tmp_path)
    with pytest.raises(ValueError, match="manifest"):
        ev.seal("hashes")
    assert ev.declared == {}
