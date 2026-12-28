"""Validate separate score exports and decode only the supplied presentation video."""
from __future__ import annotations

from fractions import Fraction
import hashlib

from .core import TM, check, local, parse, sha


def read_score(ev, media):
    """Read the export, falling back to the original legacy scene location."""
    local_score = local(ev.folder/"score.json")
    exported = local(media/"score.json") if media is not None else None
    if exported is not None and exported.is_file():
        blob = exported.read_bytes()
        ev.checked["media/score.json"] = hashlib.sha256(blob).hexdigest()
        if local_score.is_file():
            check(blob == ev.blob("score.json"), "different scores in rollout and media")
        return parse(blob), "media"
    if local_score.is_file():
        return ev.json("score.json"), "rollout"
    return None, None


def verify_video(ev, media, row):
    """Ignore file names supplied by reports. Check integer PTS against the physical clock."""
    if not row.get("video_frames"):
        return "no_decode_receipt"
    if media is None or not local(media/"video.mp4").is_file():
        return "remote_receipt"
    import av

    path = media/"video.mp4"
    expected = row["video_frames"]
    fps = 20 if row["task"] == TM else 60
    ev.checked["media/video.mp4"] = sha(path)
    check(ev.checked["media/video.mp4"] == row["video_sha256"], "exported video checksum differs")
    with av.open(str(path), mode="r", format="mp4") as reader:
        check(len(reader.streams.video) == 1, "video stream count")
        stream = reader.streams.video[0]
        stream.thread_count = 1
        check(stream.average_rate == fps, "wrong playback rate")
        count = 0
        for frame in reader.decode(stream):
            check(frame.pts is not None and frame.pts * frame.time_base == Fraction(count, fps),
                  "media PTS not on the execution clock")
            count += 1
        check(count == expected, "media frame count differs")
    return "decoded_local"
