"""CPU-only audit of a sealed execution, optional four-sensor movie and full decode."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from casr_movie import AMBER, AQUA, GREEN, Movie, lines, tile, verify
from four_policy.sim.contract import NATIVE, UNI, key
from recog07_freeze_rollout_io import encoded, hashes, publish
from tacmind_rollout import checksum, read, require


def identity(receipt):
    ids = key(*(receipt[k] for k in ("task", "method", "seed", "scene")))
    for name, value in ids.items():
        require(receipt[name] == value and type(receipt[name]) is type(value), "conflicting " + name)
    for name in ("revision", "checkpoint_sha256", "manifest_sha256", "completed_sha256", "job_sha256"):
        size = 40 if name == "revision" else 64
        require(re.fullmatch(f"[0-9a-f]{{{size}}}", receipt[name]), "invalid " + name)
        ids[name] = receipt[name]
    return ids


def accepted(path, weight=None, pixels=None):
    r = read(path / "completed.json")
    ids = identity(r)
    require(weight is None or weight == ids["checkpoint_sha256"], "wrong checkpoint")
    require(r["consumed"] is r["archive_complete"] is r["official_valid"] is True
            and type(r["success"]) is bool and not r["gaps"] and not (path / "failed.json").exists(),
            "incomplete execution evidence")
    actual = hashes(path)
    receipt_hash = actual.pop("completed.json")
    if pixels is not None:
        restored = hashes(pixels)
        require(actual.keys().isdisjoint(restored), "ambiguous raw sensor sources")
        actual.update(restored)
    require(actual == r["sha256"], "changed or missing episode artifacts")
    model = read(path / "worker.json")
    require(all(model[k] == ids[k] for k in ("train_seed", "checkpoint_sha256", "completed_sha256",
                                            "manifest_sha256")), "unbound worker")
    return ids, r, model, receipt_hash


def panel(frames, ids, t, n, status, detail):
    uni = ids["task"] == UNI
    fps = 60 if uni else 20
    color = AQUA if t < n else GREEN if status["success"] else AMBER
    verdict = "Running" if t < n else "Success" if status["success"] else status["reason"]
    name = "Texture Sorting" if uni else "Cap Retrieval"
    arm = "ACT-VT" if ids["method"] == "act" else "DP-VT"
    label = (f'{name}    /    {arm}    /    s{ids["seed"]}    /    {ids["group"]} {ids["scene"]}'
             f'      {t} / {n}      {t/fps:.3f} s      {verdict}')
    width, height = (480, 302) if uni else (448, 480)
    titles = ("Head", "Wrist") if uni else ("Agent view", "Wrist view")
    top = np.hstack([tile(im, width, height, title) for im, title in zip(frames[:2], titles)])
    pads = [tile(im, 320, 272, title) for im, title in zip(frames[2:], ("Left tactile", "Right tactile"))]
    note = lines(2*width-640, 272, [*detail, f"{fps} Hz    /    {8 if uni else 4}-step prefix"], 17)
    return np.vstack((lines(2*width, 46, [(label, color)], 20), top, np.hstack([*pads, note])))


def check_pts(path, count, fps):
    # This also supports a one-frame native recording after a first-step terminal.
    probe = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,pix_fmt,avg_frame_rate,time_base:frame=pts,pkt_pts",
                            "-of", "json", str(path)], capture_output=True, check=True)
    require(not probe.stderr, "video decoding errors")
    data = json.loads(probe.stdout)
    stream, = data["streams"]
    base = Fraction(stream["time_base"])
    require(stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
            and Fraction(stream["avg_frame_rate"]) == fps and len(data["frames"]) == count
            and all(frame.get("pts", frame.get("pkt_pts"))*base == Fraction(t, fps)
                    for t, frame in enumerate(data["frames"])),
            "wrong video frame clock")


def native_video(path, summary):
    name = "success" if summary["success"] else "failed"
    video = path / "native/video" / f'{summary["scene"]}_{name}.mp4'
    # VideoHandler writes after each action only. Its hardcoded playback rate is not control Hz.
    check_pts(video, summary["steps"], 10)
    return dict(sha256=checksum(video), decoded_frames=summary["steps"], fps=10, first_boundary=1)


def decode_video(path, count, fps):
    # Decode the actual bitstream with FFmpeg and fail on missing frames or malformed packets.
    check_pts(path, count, fps)
    report = verify(path, expected=count, fps=fps)
    return dict(report, decoded_frames=report["decoded"], bytes=path.stat().st_size, fps=fps)


def audit(path, out=None, verify_dir=None, weight=None, *, packed=None):
    cv2.setNumThreads(1)
    path = Path(path).resolve(strict=True)
    if packed is None:
        return _audit(path, out, verify_dir, weight)
    from four_policy.sim.packed import packed_pixels

    with packed_pixels(path, packed) as pixels:
        return _audit(path, out, verify_dir, weight, pixels)


def _audit(path, out, verify_dir, weight, pixels=None):
    ids, receipt, model, receipt_hash = accepted(path, weight, pixels)
    require(out is None or verify_dir is None, "choose export or read-only verification")
    uni = ids["task"] == UNI
    fps, stride, limit = (60, 8, 300) if uni else (20, 4, 552)
    n = receipt["steps"]
    require(type(n) is int and 0 < n <= limit and receipt["frames"] == n+1 and
            receipt["requests"] == len(range(0, n, stride)), "invalid receipt clock")
    if uni:
        from four_policy.sim.uni_audit import inspect
    else:
        from four_policy.sim.recog_audit import inspect
    media = None
    if out is not None:
        # Canonicalize *before* mkdir(parents=True). A path with a missing component followed
        # by ".." must never create intermediate directories inside the sealed input.
        media = Path(out).resolve()
        require(not media.is_relative_to(path) and not os.path.lexists(out) and not os.path.lexists(media),
                "choose a new output directory outside the original")
        require(not any(((d / "READY").is_file() and (d / "summary.json").is_file())
                        or ((d / "terminal.json").is_file() and (d / "completed.json").is_file())
                        for d in media.parents), "cannot add files below another sealed archive")
        media.mkdir(parents=True, exist_ok=False)
    with Movie(media / "video.mp4", fps=fps, threads=1) if media else nullcontext() as movie:
        options = {} if pixels is None else {"pixels": pixels}
        score, auxiliary = inspect(path, ids, receipt, model, movie, **options)
    native = "result.json" if uni else "results.json"
    status = ("official_valid", "success", "reason", "steps", "archive_complete", "frames", "requests")
    summary = dict(ids, **{k: receipt[k] for k in status},
                   native_task=NATIVE[ids["task"]], reset_sha256=receipt["sha256"]["reset.json"],
                   prefix_start=int(ids["method"] == "diffusion"), prefix_length=stride,
                   receipt_sha256=receipt_hash, trajectory_sha256=receipt["sha256"]["trajectory.npz"],
                   native_sha256=receipt["sha256"][native], **auxiliary)
    score.update(receipt_sha256=receipt_hash, native_sha256=summary["native_sha256"], official_valid=True)
    if media is None and verify_dir is None:
        return summary
    if verify_dir is not None:
        media = Path(verify_dir).resolve(strict=True)
        files = hashes(media)
        files.pop("READY")
        require(files == read(media / "READY") and set(files) ==
                {"score.json", "summary.json", "video.json", "video.mp4"}, "invalid media seal")
    video = decode_video(media / "video.mp4", n+1, fps)
    if uni:
        video["native"] = native_video(path, summary)
    if out is not None:
        publish(media / "score.json", score)
        publish(media / "video.json", video)
    else:
        require(encoded(score) == (media / "score.json").read_bytes(), "changed score")
        require(encoded(video) == (media / "video.json").read_bytes(), "changed video or decode")
    summary.update(video_sha256=video["sha256"], decoded_frames=video["decoded_frames"], video_decodable=True,
                   score_sha256=checksum(media / "score.json"))
    if out is not None:
        publish(media / "summary.json", summary)
        publish(media / "READY", hashes(media))
    else:
        require(summary == read(media / "summary.json"), "changed summary")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--packed", type=Path, help="Recog raw/*.rgb tar.zst when stored separately")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="create new media outside the episode")
    mode.add_argument("--verify", type=Path, help="recompute and fully decode an existing media directory")
    args = p.parse_args()
    print(json.dumps(audit(args.episode, args.out, args.verify, args.checkpoint_sha256, packed=args.packed),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
