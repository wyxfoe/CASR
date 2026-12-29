"""Decode every video frame on one CPU thread. Missing video never changes a score."""
import json
import subprocess
from fractions import Fraction

from .common import encoded, read, require, sha


def probe(path, cache=None):
    checksum = sha(path)
    entry = cache / f"{checksum}.json" if cache else None
    if entry and entry.is_file():
        info = read(entry)
        require(info["video_sha256"] == checksum, "wrong decode cache key")
        return info
    result = subprocess.run([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=codec_name,nb_read_frames,width,height,avg_frame_rate",
        "-of", "json", str(path.resolve()),
    ], capture_output=True, timeout=180, check=True)
    require(not result.stderr.strip(), "video decoder error")
    stream, = json.loads(result.stdout)["streams"]
    require(stream["codec_name"] in ("h264", "hevc", "mpeg4", "av1"), "unknown codec")
    info = dict(video_sha256=checksum, frames=int(stream["nb_read_frames"]),
                width=int(stream["width"]), height=int(stream["height"]),
                fps=str(Fraction(stream["avg_frame_rate"])), codec=stream["codec_name"])
    require(info["frames"] > 0 and min(info["width"], info["height"]) > 0, "empty video")
    if entry:
        cache.mkdir(parents=True, exist_ok=True)
        with entry.open("xb") as stream:
            stream.write(encoded(info))
    return info


def check_video(path, steps, expected=None, cache=None, *, trial=None):
    if not path.is_file():
        return {"video_status": "missing"}
    try:
        info = probe(path, cache)
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe is required for private video verification") from exc
    except (ValueError, KeyError, subprocess.SubprocessError, ZeroDivisionError):
        return {"video_status": "decode_error", "video_sha256": sha(path)}
    ok = info["frames"] == steps + 1 and info["fps"] == "20"
    if expected:
        ok &= all(expected.get(k) == info[v] for k, v in (
            ("sha256", "video_sha256"), ("decoded_frames", "frames"),
            ("width", "width"), ("height", "height")))
        for key, value in (("bytes", path.stat().st_size), ("codec", info["codec"]), ("fps", 20),
                           ("first_state", 0), ("last_state", steps), ("pts_checked", True)):
            if key in expected:
                ok &= expected[key] == value
        if trial and "panels" in expected:
            panel = {k: trial[k] for k in ("mode", "seed", "scene", "steps", "receipt_sha256")}
            ok &= expected["panels"] == [panel]
    return dict(video_status="decoded" if ok else "mismatch", **info)
