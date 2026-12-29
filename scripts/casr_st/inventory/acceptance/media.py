"""Verify display frames, collection receipts and any locally retained lossless archives."""
from fractions import Fraction
import hashlib
import json
import subprocess
import tarfile

from ..identity import OLD, require
from .common import checksum, hex_id, match, present, read, suffix, token
from .physical import STREAMS

RAW = {f"raw/{k}.rgb" for k in STREAMS}
LIGHT = {"events.jsonl", "frames.json", "goals.json", "plans.npz", "requests.json", "reset.json",
         "reset_entered.json", "results.json", "trace.json", "trajectory.npz"}


def files(folder, receipt):
    hashes = receipt["sha256"]
    clip = f"seed{receipt['scene']:05d}_clipped_actions.npz"
    require(set(hashes) in (LIGHT | RAW, LIGHT | RAW | {clip}), "native member list")
    require(not (folder / "failed.json").exists(), "ambiguous native receipt")
    for name, h in hashes.items():
        hex_id(h)
        if name not in RAW or present(folder / name):
            checksum(folder / name, h)
    return sum(present(folder / k) for k in RAW)


def stream_check(info, count):
    stream, = info["streams"]
    match(stream, codec_name="h264", width=1280, height=720, avg_frame_rate="20/1")
    frames = info["frames"]
    require(len(frames) == count, "decoded frame count")
    tick = Fraction(stream["time_base"])
    require(tick > 0, "invalid time base")
    for i, f in enumerate(frames):
        pts = f.get("pts", f.get("pkt_pts"))
        require(type(pts) is int and pts*tick*20 == i and f["best_effort_timestamp"] == pts
                and (f["width"], f["height"]) == (1280, 720), "video timestamp or geometry")


def decode(movie, n):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,avg_frame_rate,width,height,time_base:frame=pts,pkt_pts,best_effort_timestamp,width,height",
         "-of", "json", str(movie)], timeout=180, capture_output=True, check=True)
    require(not result.stderr.strip(), "video decode error")
    stream_check(json.loads(result.stdout), n)


def tar_members(path, expected):
    """Read each archive member in memory-bounded chunks. No extraction to disk."""
    seen = set()
    with subprocess.Popen(["zstd", "-q", "-dc", str(path)], stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    name = member.name.removeprefix("./")
                    if member.isdir() and name in (".", "raw"):
                        continue
                    require(member.isfile() and name in expected and name not in seen, "unexpected tar member")
                    h = hashlib.sha256()
                    with tar.extractfile(member) as body:
                        for chunk in iter(lambda: body.read(1 << 20), b""):
                            h.update(chunk)
                    require(h.hexdigest() == expected[name], "tar member hash")
                    seen.add(name)
            while proc.stdout.read(1 << 20):
                pass
        finally:
            proc.stdout.close()
    require(proc.returncode == 0 and seen == expected.keys(), "incomplete archive")


def collection(record, row, archive, count):
    m, s, i = row["mode"], row["seed"], row["scene"]
    match(record, key=token(m, s, i), mode=m, seed=s, scene=i, success=bool(row["success"]),
          correct_lift=row["correct_lift"], steps=row["steps"], frames=row["steps"]+1,
          receipt_sha256=row["receipt_sha256"], movie_sha256=row["video_sha256"],
          score_sha256=row["score_sha256"], archive=archive, members_verified=count,
          verified=True, mirrors=2)
    hex_id(record["archive_sha256"])
    require(type(record["bytes"]) is int and record["bytes"] > 0, "archive size")


def media(root, row, receipt, score, old, raw_count):
    mode, seed, scene = row["mode"], row["seed"], row["scene"]
    tail = suffix(mode, seed, scene)
    folder = root / "media" / tail
    movie = folder / "video.mp4"
    package = "evidence/" + str(tail) + ".tar.zst"
    expected = dict(receipt["sha256"], **{"completed.json": row["receipt_sha256"]})
    result = dict(video_sha256=None, video_status="missing", decoded_frames=None,
                  collection_sha256=None, archive_sha256=None, archive_bytes=None, mirrors=None,
                  member_count=len(expected), raw_local=raw_count, archive_status="pending")
    if present(movie):
        result["video_sha256"] = checksum(movie)
        if score:
            meta = score["video"]
            match(meta, sha256=result["video_sha256"], bytes=movie.stat().st_size, codec="h264",
                  width=1280, height=720, fps=20, decoded_frames=row["steps"]+1,
                  first_state=0, last_state=row["steps"], pts_checked=True)
            panel, = meta["panels"]
            match(panel, mode=mode, seed=seed, scene=scene, steps=row["steps"],
                  receipt_sha256=row["receipt_sha256"])
        decode(movie, row["steps"]+1)
        result.update(video_status="decoded", decoded_frames=row["steps"]+1)
    if mode in OLD:
        mark = root / "control/vault_check" / (old["book"]+".json")
        rec = read(mark)
        match(rec, archive=package, sha256=old["archive_sha256"], bytes=int(old["archive_bytes"]))
        match(result, video_sha256=old["video_sha256"])
        result.update(collection_sha256=checksum(mark), archive_status="legacy_vault",
                      archive_sha256=rec["sha256"], archive_bytes=rec["bytes"])
    else:
        control = root / "control/collected"
        name = token(mode, seed, scene)
        mark, moved = control / (name+".json"), control / (name+".migrated.json")
        if not present(mark):
            require(not present(moved), "unbound migration")
            return result
        record = read(mark)
        if not score or not result["video_sha256"]:
            # A receipt that has arrived before the media cannot prove local video coverage.
            expected_row = dict(row, **result)
            if not score:
                expected_row["score_sha256"] = hex_id(record["score_sha256"])
            if not result["video_sha256"]:
                expected_row["video_sha256"] = hex_id(record["movie_sha256"])
            collection(record, expected_row, package, len(expected))
            if present(moved):
                match(read(moved), sha256=checksum(mark))
            return result
        collection(record, dict(row, **result), package, len(expected))
        result.update(collection_sha256=checksum(mark), archive_status="mirrored",
                      archive_sha256=record["archive_sha256"], archive_bytes=record["bytes"], mirrors=2)
        if present(moved):
            match(read(moved), sha256=result["collection_sha256"])
    path = root / package
    if present(path):
        require(path.stat().st_size == result["archive_bytes"], "changed local archive size")
        checksum(path, result["archive_sha256"])
        tar_members(path, expected)
        result.update(archive_status="local_verified")
    return result
