"""Shared bounded readers for release indices and RGB streams."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np


def json_lines(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def release_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Release path escapes dataset root: {relative!r}")
    return path


def stack_rgb(streams, size):
    """Stack native RGB or resize to a common (height, width) before stacking."""
    from PIL import Image

    streams = list(streams)
    if size is not None:
        height, width = size
        streams = [np.stack([np.asarray(Image.fromarray(frame).resize(
            (width, height), Image.Resampling.BILINEAR)) for frame in stream])
                   for stream in streams]
    return np.stack(streams)


def jpeg_rows(dataset, rows):
    from PIL import Image

    frames = []
    for index in range(rows.start, rows.stop):
        raw = dataset[index]
        with Image.open(BytesIO(raw.tobytes() if hasattr(raw, "tobytes") else raw)) as image:
            frames.append(np.asarray(image.convert("RGB")))
    return np.stack(frames)


def video_rows(path: Path, rows: slice):
    """Decode by frame ordinal, discarding prefix frames used to reach the window."""
    from itertools import islice

    import av

    with av.open(str(path), mode="r") as video:
        frames = [frame.to_ndarray(format="rgb24")
                  for frame in islice(video.decode(video=0), rows.start, rows.stop)]
    if len(frames) != rows.stop - rows.start:
        raise ValueError(f"{path}: video ended before frame {rows.stop}")
    return np.stack(frames)
