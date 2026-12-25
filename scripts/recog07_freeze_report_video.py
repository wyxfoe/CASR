"""Uncut 20 Hz Recog 07 videos from accepted native RGB streams. CPU only."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from recog07_freeze_report import atomic, encoded, output_path, saved_score
from recog07_freeze_report_archive import (
    METRICS, MODES, OFFSETS, PROJECT, SCENES, SHAPES, Key, bytehash, filehash,
    read_index, receipt, require, verified,
)

BG, PANEL, TILE = (12, 19, 28), (22, 32, 45), (33, 46, 61)
WHITE, SUBTLE = (240, 247, 252), (173, 193, 210)
BLUE, CYAN, PASS, FAIL = (127, 181, 255), (96, 216, 209), (132, 229, 164), (255, 174, 128)
FPS = 20


def text(img, label, x, y, size=.58, color=WHITE, weight=1, *, right=False):
    font = cv2.FONT_HERSHEY_DUPLEX
    if right:
        x -= cv2.getTextSize(label, font, size, weight)[0][0]
    cv2.putText(img, label, (x, y), font, size, color, weight, cv2.LINE_AA)


def box(img, x, y, w, h, color):
    img[y:y+h, x:x+w] = color


def display(img, frame, x, y, w, h):
    if frame is None:
        box(img, x, y, w, h, TILE)
        text(img, "NO FRAME", x+w//2-45, y+h//2+5, .47, SUBTLE)
    else:
        require(w*frame.shape[0] == h*frame.shape[1], "distorted sensor aspect ratio")
        if (w, h) != (frame.shape[1], frame.shape[0]):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        img[y:y+h, x:x+w] = frame


@dataclass
class Source:
    key: Key
    steps: int | None
    success: bool | None
    views: dict
    hashes: dict
    receipt_sha256: str | None
    caveat: str = ""

    @property
    def verdict(self):
        if self.success is None:
            return "NO VERDICT", SUBTLE
        return ("FINAL PASS", PASS) if self.success else ("FINAL FAIL", FAIL)

    def pixels(self, i):
        if self.steps is None:
            return {}
        j = min(i, self.steps)
        data = {}
        for name, view in self.views.items():
            if j < len(view) and name in self.hashes.get(j, {}):
                require(bytehash(view[j]) == self.hashes[j][name], f"{name} frame {j}")
                data[name] = view[j]
        return data

    def describe(self):
        return dict(**self.key.fields(), steps=self.steps, success=self.success,
                    receipt_sha256=self.receipt_sha256, caveat=self.caveat,
                    indexed_frames={name: sum(i < len(view) and name in rows
                                              for i, rows in self.hashes.items())
                                    for name, view in self.views.items()})


def source(run, index, key):
    if key not in index:
        return Source(key, None, None, {}, {}, None, "NOT ACCEPTED")
    saved = saved_score(run, key, index)
    row = index[key]
    info = receipt(run, row)
    files = info["sha256"]
    base = run / key.directory
    hashes, views = {}, {}
    if "frames.json" in files:
        frames = verified(base / "frames.json", files["frames.json"])
        for f in frames:
            i = f["t"]
            require(type(i) is int and 0 <= i <= 552 and i not in hashes
                    and abs(f["time_s"]-i/FPS) < 1e-10 and f["scene_seed"] == key.scene,
                    "incorrect video frame clock")
            hashes[i] = f["sha256"]
    for k, shape in SHAPES.items():
        rel = f"raw/{k}.rgb"
        p = base / rel
        if rel not in files:
            continue
        require(p.resolve() == p and filehash(p) == files[rel], f"changed video source {k}")
        n, rem = divmod(p.stat().st_size, int(np.prod(shape)))
        require(n <= 553 and (not rem or not info["archive_complete"]), "invalid native file length")
        if n:
            views[k] = np.memmap(p, dtype=np.uint8, mode="r", shape=(n, *shape))
    steps = info["steps"] if info["official_valid"] else max(hashes, default=None)
    if info["archive_complete"]:
        require(saved["episode"]["pixels_verified"] and set(views) == set(SHAPES)
                and set(hashes) == set(range(steps+1)) and all(len(v) == steps+1 for v in views.values())
                and all(set(x) == set(SHAPES) for x in hashes.values()), "unverified complete video")
    return Source(key, steps, info["success"], views, hashes, row["receipt_sha256"],
                  "" if info["archive_complete"] else "RECORDING GAP")


def progress(img, x, y, w, frame, steps, color):
    box(img, x, y, w, 4, TILE)
    if steps:
        box(img, x, y, round(w*min(1, frame/steps)), 4, color)


def single(src, i):
    """Two native 448x448 views and both native 320x240 pads, with no overlays on pixels."""
    frame = src.pixels(i)
    img = np.empty((720, 1280, 3), np.uint8)
    img[:] = BG
    color = BLUE if src.key.window == "R4" else CYAN
    label, status = src.verdict
    text(img, f"RECOG 07    /    SCENE {src.key.scene}", 20, 44, .85, SUBTLE)
    text(img, f"{src.key.window}    {src.key.mode.upper()}", 482, 45, .94, color, 2)
    text(img, label, 1260, 45, .88, status, 2, right=True)
    box(img, 20, 72, 1240, 1, TILE)
    for name, title, x, y, w, h in (
        ("agentview", "AGENT VIEW", 20, 128, 448, 448),
        ("wristview", "WRIST VIEW", 480, 128, 448, 448),
        ("gsmini_left", "LEFT PAD", 940, 128, 320, 240),
        ("gsmini_right", "RIGHT PAD", 940, 406, 320, 240),
    ):
        text(img, title, x, y-12, .55, SUBTLE)
        display(img, frame.get(name), x, y, w, h)
    text(img, f"STEP   {i:03d} / {src.steps:03d}", 20, 624, .85, WHITE)
    text(img, f"{i/FPS:05.2f} s    /    20 Hz", 480, 624, .78, WHITE)
    text(img, src.caveat or ("ENDED" if i == src.steps else "CONTROL TIME"), 20, 662, .54, color)
    progress(img, 20, 690, 1240, i, src.steps, color)
    return img


def cell(img, src, i):
    img[:] = PANEL
    color = BLUE if src.key.window == "R4" else CYAN
    label, status = src.verdict
    box(img, 0, 0, 5, 46, color)
    text(img, src.key.window, 15, 31, .78, color, 2)
    text(img, src.key.mode.upper(), 99, 31, .73, WHITE, 1)
    text(img, label, 608, 31, .65, status, 1, right=True)
    pixels = src.pixels(i)
    if not pixels:
        text(img, src.caveat or "NO INDEXED FRAMES", 155, 236, .86, SUBTLE)
    else:
        for name, x in (("agentview", 12), ("wristview", 316)):
            display(img, pixels.get(name), x, 48, 296, 296)
        for name, x in (("gsmini_left", 12), ("gsmini_right", 176)):
            display(img, pixels.get(name), x, 354, 156, 117)
    if src.steps is not None:
        text(img, f"STEP  {min(i, src.steps):03d} / {src.steps:03d}", 355, 392, .67)
        message = "ENDED" if i >= src.steps else "RUNNING"
        if src.caveat and i < src.steps:
            message = src.caveat
        text(img, message, 355, 429, .63, status if i >= src.steps else SUBTLE)
        progress(img, 355, 459, 252, i, src.steps, color)


def comparison(sources, i):
    img = np.empty((1080, 1920, 3), np.uint8)
    img[:] = BG
    text(img, f"RECOG 07    /    SCENE {sources[0].key.scene}", 16, 44, .94, WHITE, 2)
    text(img, "Agent + wrist view      /      Left + right pad", 597, 42, .72, SUBTLE)
    text(img, f"STEP {i:03d}     {i/FPS:05.2f} s     20 Hz", 1903, 44, .82, WHITE, right=True)
    for pos, src in enumerate(sources):
        row, col = divmod(pos, 3)
        y, x = 74+row*500, 12+col*636
        cell(img[y:y+488, x:x+624], src, i)
    return img


def verify_video(path, width, height, count):
    """Decode the entire bitstream. Also verify each presentation timestamp."""
    import av

    with av.open(str(path), mode="r") as reader:
        require(len(reader.streams) == len(reader.streams.video) == 1, "expected silent video")
        stream = reader.streams.video[0]
        stream.thread_count = 1
        require(stream.codec_context.name == "h264" and stream.average_rate == FPS,
                "video codec or rate")
        frames = 0
        for i, f in enumerate(reader.decode(stream)):
            require(not f.is_corrupt and f.width == width and f.height == height
                    and f.pts is not None and f.pts*f.time_base == Fraction(i, FPS),
                    f"corrupt or misaligned video frame {i}")
            frames += 1
    require(frames == count and frames > 0, "decoded frame count differs")
    return dict(width=width, height=height, decoded_frames=frames, fps=FPS, codec="h264",
                first_state=0, last_state=frames-1, pts_checked=True)


def encode(path, sources, multi):
    import av

    width, height = (1920, 1080) if multi else (1280, 720)
    count = max(src.steps for src in sources if src.steps is not None)+1
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as writer:
        video = writer.add_stream("libx264", rate=FPS)
        video.width, video.height = width, height
        video.pix_fmt = "yuv420p"
        video.thread_count = 1
        video.options = {"crf": "17", "preset": "veryfast", "threads": "1"}
        for i in range(count):
            rgb = comparison(sources, i) if multi else single(sources[0], i)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            writer.mux(video.encode(frame))
        writer.mux(video.encode(None))
    return verify_video(path, width, height, count)


def render(run, index, scene, *, key=None, allow_gaps=False):
    multi = key is None
    if multi:
        keys = [Key(w, m, scene) for w in OFFSETS for m in MODES]
        require(allow_gaps or all(k in index for k in keys), "need all accepted scene keys")
        name = f"scene_{scene}"
    else:
        require(key.scene == scene and key in index, "not an accepted scene")
        keys, name = [key], key.identifier
    folder = run / "analysis" / "videos"
    video_path, info_path = folder / (name+".mp4"), folder / (name+".json")
    for path in (video_path, info_path):
        output_path(run, path)
    sources = [source(run, index, k) for k in keys]
    require(any(s.steps is not None and s.hashes and s.views for s in sources),
            "no verifiable source frames")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "movie.mp4"
        checks = encode(path, sources, multi)
        checks.update(project=PROJECT, metrics_sha256=METRICS, scene_seed=scene,
                      kind="comparison" if multi else "episode",
                      path=str(video_path.relative_to(run)), bytes=path.stat().st_size,
                      sha256=filehash(path), sources=[s.describe() for s in sources])
        os.link(path, video_path)
        atomic(info_path, encoded(checks))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cmds = parser.add_subparsers(required=True, dest="command")
    episode = cmds.add_parser("episode")
    episode.add_argument("--window", choices=tuple(OFFSETS), required=True)
    episode.add_argument("--mode", choices=MODES, required=True)
    scene = cmds.add_parser("compare")
    scene.add_argument("--allow-gaps", action="store_true", help="only for a final, incomplete roster")
    for sub in (episode, scene):
        sub.add_argument("--run", type=Path, required=True)
        sub.add_argument("--scene", type=int, choices=SCENES, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", 'set CUDA_VISIBLE_DEVICES=""')
    cv2.setNumThreads(1)
    run = args.run.absolute()
    index, _ = read_index(run)
    key = Key(args.window, args.mode, args.scene) if args.command == "episode" else None
    result = render(run, index, args.scene, key=key, allow_gaps=getattr(args, "allow_gaps", False))
    print(result["path"], result["decoded_frames"], result["sha256"])


if __name__ == "__main__":
    main()
