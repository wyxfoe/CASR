"""Build the private four-stream figure from the original validation episode ep195.

--archive points to the FR3 segment index directory, --cache to the episode
NPZ directory, --source to the long LeRobot v2.1 directory, --out to a new
private destination. Only the original JPEGs are plotted, grouped by record
row, with acquisition time relative to frame zero. The gripper can occlude
the tip. This expert demonstration cannot verify drops or policy outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

import fr3_subtasks as fr3
from adaptive_audit.core import check, parse, sha

from .common import checked, seal, table, write_csv, write_json

EP = "ep195"
INDEX = "0834bfc531eb9a550c7133a831010ba208aa74278ee66d107bb1bb964743e53f"
PARQUET = "09bcafa7168751395572880a5a7b73c04ca694d310fc0154aa456d6bfe1422aa"
SOURCE = Path("data/chunk-000/episode_000175.parquet")  # 20 LT demonstrations precede long.
STREAMS = ("cam_front", "cam_high", "tactile_left", "tactile_right")
# Hand-picked from the same record. These are illustrations, not policy windows.
PICKS = (
    (280, "Grip cap", "夹爪覆盖盖沿，无法量出旋转角"),
    (1390, "Lift cap", "正面可见瓶盖与瓶口分离，高位投影重叠"),
    (1477, "Set down", "线缆遮挡部分正面视野，高位可见瓶盖已放下"),
    (1744, "Grip bulb", "高位可见蓝色胶头，夹爪遮住接触面"),
    (1900, "Move to bottle", "正面可见管身，高位可辨瓶口方位"),
    (2179, "In bottle", "瓶身挡住管尖，无法判断吸液量"),
    (2449, "Above gauze", "高位可见纱布，管尖与背景重叠"),
    (2578, "Stain visible", "可见纱布着色，无法核实单滴或液量"),
    (2920, "Back in stand", "高位可见夹爪张开，正面支架挡住部分管身"),
    (3163, "Grip gauze", "夹爪遮住部分纱布，不能测出接触力"),
    (3238, "Over box", "纱布与透明盒沿投影重叠，不能估计高度"),
    (3316, "In box", "正面可见盒内纱布，高位视野边缘裁去部分盒体"),
)


def validation_record(index):
    split = fr3.partitions()  # Calls the repository's split_names(seed=0), on names only.
    check(index["split"] == split and EP in split["val"] and EP not in split["test"],
          "ep195 is not verified validation data")
    record = index["records"][EP]
    check(record["split"] == "val" and record["first_missing"] == "ok"
          and index["start_inclusive_stop_exclusive"], "invalid segment record")
    return record


def selected(bounds):
    check(len(bounds) == 5 and bounds[0] == 0, "incomplete demonstration")
    check(all(a[0] < b[0] for a, b in zip(PICKS, PICKS[1:])), "out-of-order frames")
    rows = []
    for i, (frame, label, limitation) in enumerate(PICKS):
        j = i // 3
        lo, hi = bounds[j:j+2]
        check(lo <= frame < hi, "selection crosses a segment boundary")
        rows.append(dict(episode=EP, split="val", task=fr3.TASKS[j], start=lo, stop=hi,
                         frame=frame, label=label, limitation=limitation))
    return rows


def acquisition(source, numeric):
    fields = ("frame_index", "episode_index", "timestamp", "source_timestamp", "observation.state",
              "observation.pose", "action", "observation.pose_wrench_valid")
    data = source.read(columns=fields, use_threads=False)
    check(len(data) == len(numeric["timestamp"]), "record length mismatch")
    np.testing.assert_array_equal(data["frame_index"].to_numpy(), np.arange(len(data)))
    check((data["episode_index"].to_numpy() == 175).all(), "wrong original episode")
    for field, key in zip(fields[4:], ("state", "pose", "action", "valid"), strict=True):
        a = data[field].combine_chunks()
        values = a.values.to_numpy() if field != fields[-1] else a.to_numpy(zero_copy_only=False)
        np.testing.assert_array_equal(values.reshape(numeric[key].shape), numeric[key])
    np.testing.assert_array_equal(data["timestamp"].to_numpy(), numeric["timestamp"])
    t = data["source_timestamp"].to_numpy()
    check(np.isfinite(t).all() and np.all(np.diff(t) > 0), "unordered acquisition clock")
    return t - t[0]


def cached_frames(path, name, frames, expected_shape):
    """Stream the original compressed member forward, retaining selected rows only."""
    with ZipFile(path) as archive, archive.open(f"{name}.npy") as stream:
        fmt = np.lib.format
        check(fmt.read_magic(stream) == (1, 0), "unexpected NPY version")
        shape, fortran_order, dtype = fmt.read_array_header_1_0(stream)
        check(shape == expected_shape and not fortran_order and dtype == np.uint8, "cache format")
        size = int(np.prod(shape[1:]))
        base = stream.tell()
        for frame in frames:
            stream.seek(base + frame*size)
            yield np.frombuffer(stream.read(size), dtype=dtype).reshape(shape[1:])


def compare_cache(cache, frames, images, n):
    for name, channels, layout in (("cams", STREAMS[:2], (n, 2, 256, 256, 3)),
                                   ("tactile", STREAMS[2:], (n, 2, 224, 128))):
        rows = cached_frames(cache, name, frames, layout)
        for frame, row in zip(frames, rows, strict=True):
            for channel, reference in zip(channels, row, strict=True):
                with Image.open(io.BytesIO(images[frame, channel])) as im:
                    expected = (640, 480) if name == "cams" else (400, 700)
                    check(im.format == "JPEG" and im.mode == "RGB" and im.size == expected, "source image")
                    # Match the archived cache builder solely for verification. Draw the original JPEG.
                    resized = im.resize(reference.shape[1::-1], Image.Resampling.BILINEAR)
                    array = np.asarray(resized)
                    np.testing.assert_array_equal(reference, array if name == "cams" else array[..., 0])


def extract(source, frames):
    data, previous = {}, {}
    repeats = dict.fromkeys(STREAMS[2:], 0)
    offset = 0
    for group in range(source.num_row_groups):
        count = source.metadata.row_group(group).num_rows
        chosen = set(frames).intersection(range(offset, offset + count))
        streams = STREAMS if chosen else STREAMS[2:]
        names = ["observation.images." + stream for stream in streams]
        batch = source.read_row_group(group, columns=names, use_threads=False)
        for stream, column in zip(streams, names, strict=True):
            field = batch[column]
            for frame in (range(offset, offset + count) if stream in repeats else sorted(chosen)):
                blob = field[frame - offset].as_py()["bytes"]
                if stream in repeats:
                    same = previous.get(stream) == blob
                    repeats[stream] += int(same)
                    check(frame not in chosen or not same, "repeated pad image selected")
                    previous[stream] = blob
                if frame in chosen:
                    data[frame, stream] = blob
        offset += count
    check(len(data) == 4*len(frames), "incomplete four-stream selection")
    return data, repeats


def build(archive, cache, source_dir, out):
    index = parse(checked(archive / "index.json", INDEX).read_bytes())
    record = validation_record(index)  # Must precede opening any payload.
    path = cache / (EP + ".npz")
    checked(Path(fr3.__file__), index["script"])
    check(fr3.archive_signature(path) == record["archive"], "cache CRC or length")
    numeric = fr3.vectors(path)
    cuts, events, reason = fr3.segment(numeric["pose"], numeric["state"])
    check((cuts, events, reason) == (record["bounds"], record["events"], "ok"), "changed boundaries")
    segments = table(checked(archive / "segments.csv", index["csv"]))
    verified = [(r["task"], int(r["start"]), int(r["stop"])) for r in segments
                if r["episode"] == EP and r["split"] == "val" and r["reason"] == "included"]
    check(verified == list(zip(fr3.TASKS, cuts, cuts[1:])), "wrong segment table")
    rows = selected(cuts)
    frames = [r["frame"] for r in rows]

    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with pq.ParquetFile(checked(source_dir / SOURCE, PARQUET), pre_buffer=False) as source:
        clock = acquisition(source, numeric)
        images, repeats = extract(source, frames)
    check(np.isclose(1/np.diff(clock).mean(), record["clock"]["hz"]), "clock rate")
    compare_cache(path, frames, images, len(clock))
    for row in rows:
        t = row["frame"]
        row.update(source_elapsed_s=f"{clock[t]:.6f}", nominal_s=f"{t/30:.6f}")

    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (out / "images").mkdir()
    media = []
    for t in frames:
        for stream in STREAMS:
            file = f"images/{EP}_{t:04d}_{stream}.jpg"
            blob = images[t, stream]
            (out / file).write_bytes(blob)
            media.append(dict(episode=EP, frame=t, stream=stream, file=file,
                              sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob)))
    write_csv(out / "fr3_keyframes.csv", rows)
    write_csv(out / "fr3_media.csv", media)
    write_json(out / "fr3_checks.json", dict(
        episode=EP, split="val", bounds=cuts, frame_count=len(clock), frames=frames,
        acquisition_duration_s=float(clock[-1]), acquisition_hz=record["clock"]["hz"],
        nominal_hz=30, repeated_adjacent_jpeg=repeats, selected_cache_matches=len(media),
        event_proxies=events, index_sha256=INDEX, segments_sha256=index["csv"],
        segmenter_sha256=index["script"],
        original_episode=175, original_file=SOURCE.as_posix(), original_sha256=PARQUET,
        synchronization="same record row, no independent sensor exposure timestamps",
        selection="three manually reviewed frames per segment, both pad JPEGs differ from previous row"))
    from .figure import render
    render(out)
    figures = []
    for ext, role in (("svg", "editable"), ("pdf", "vector_labels_original_pixels"), ("png", "preview")):
        path = out / f"fr3_ep195.{ext}"
        figures.append(dict(episode=EP, split="val", kind="expert_demonstration", role=role,
                            file=path.name, sha256=sha(path), keyframes="fr3_keyframes.csv",
                            media="fr3_media.csv", access="private"))
    write_csv(out / "figure_index.csv", figures)
    seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "cache", "source", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    build(args.archive, args.cache, args.source, args.out)
