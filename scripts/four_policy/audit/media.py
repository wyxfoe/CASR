"""Verify both media seal versions and decode the actual videos with a single CPU thread."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess

from .common import NA, T, U, digest, expect, require
from .packets import checked, load


def decode(path, frames, fps):
    result = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
                             "-show_entries", "stream=avg_frame_rate,time_base:frame=pts,pkt_pts",
                             "-of", "json", str(path.resolve())], cwd=Path.cwd(), capture_output=True)
    require(result.returncode == 0 and not result.stderr, "video decode failure")
    data = json.loads(result.stdout)
    stream, = data["streams"]
    pts = [f.get("pts", f.get("pkt_pts")) for f in data["frames"]]
    unit = Fraction(stream["time_base"])
    require(len(pts) == frames and Fraction(stream["avg_frame_rate"]) == fps
            and all(p is not None and p*unit == Fraction(i, fps) for i, p in enumerate(pts)),
            "video duration, PTS or frame rate mismatch")
    return len(pts)


def crosscheck(summary, score, task, identity, raw):
    status = {name: raw[name] for name in ("success", "steps", "reason")}
    expect(summary, **identity, **status, official_valid=True, archive_complete=True,
           frames=raw["frames"], requests=raw["requests"], decoded_frames=raw["frames"])
    for r in (score, summary):
        expect(r, official_valid=True, native_sha256=raw["native_sha256"], receipt_sha256=raw["receipt_sha256"])
    expect(score["episode"], **identity, **status)
    expect(summary, trajectory_sha256=raw["trajectory_sha256"])
    expect(score["checks"], verified_input_packets=raw["requests_checked"], pixels_verified=True)
    if task == U:
        if "diagnostic" in raw:
            expect(score["episode"], stage=raw["diagnostic"])
        for r in (summary, score["episode"]):
            expect(r, choice=raw["choice"], goal=raw["goal"])
    else:
        expect(summary, target_slot=int(raw["target_slot"]), permutation=raw["permutation"],
               correct_lift=raw["correct_lift"], placement_den=raw["correct_lift"])
        expect(score["episode"], correct_lift=raw["correct_lift"],
               target_lift_i=None if raw["target_lift_i"] == NA else raw["target_lift_i"])
    # 3352ceb omitted the following fields. Always recover them from the physical record.
    extra = dict(native_task=U if task == U else "recog/07", video_decodable=True,
                 **{f: None if raw[f] == NA else raw[f] for f in
                    ("reset_sha256", "noise_seed0", "target_lift_i", "prefix_start", "prefix_length")})
    expect(summary, **{k: v for k, v in extra.items() if k in summary})


def verify(run, ep, book, identity, raw):
    directory = run/"media"/book
    task, scene = identity["task"], identity["scene"]
    uni = task == U
    fps = 60 if uni else 20
    if not (directory/"READY").is_file():
        return dict(archive_ok=0, video_decodable=NA, video=NA, video_sha256=NA, score_sha256=NA)
    seal = load(directory/"READY")
    require(seal.keys() == {"summary.json", "score.json", "video.json", "video.mp4"}, "wrong media seal")
    for name, value in seal.items():
        checked(directory/name, value)
    summary, score, video = (load(directory/name) for name in ("summary.json", "score.json", "video.json"))
    crosscheck(summary, score, task, identity, raw)
    expect(summary, score_sha256=seal["score.json"], video_sha256=seal["video.mp4"])
    count = decode(directory/"video.mp4", raw["frames"], fps)
    expect(video, decoded_frames=count, decoded=count, sha256=seal["video.mp4"], fps=fps,
           bytes=(directory/"video.mp4").stat().st_size)
    original_hash = original_frames = NA
    if uni:
        name = f'{scene}_{"success" if raw["success"] else "failed"}.mp4'
        original = ep/"native/video"/name
        original_hash = digest(original)
        original_frames = decode(original, raw["steps"], 10)
        if "native" in video:
            expect(video["native"], sha256=original_hash, decoded_frames=original_frames, fps=10, first_boundary=1)
    require(load(directory/"READY") == seal, "media changed during verification")
    return dict(archive_ok=1, video_decodable=1, video=f"media/{book}/video.mp4",
                video_sha256=seal["video.mp4"], score_sha256=seal["score.json"],
                ready_sha256=digest(directory/"READY"), summary_sha256=seal["summary.json"],
                decoded_frames=count, native_video_sha256=original_hash, native_decoded_frames=original_frames)
