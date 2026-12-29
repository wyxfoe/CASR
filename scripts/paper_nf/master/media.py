"""Derive media references from the same ledger. All paths are relative to authorized runs/."""
from pathlib import PurePosixPath

from paper_nf.B.common import check, index, read

from .ledger import FAMILY, SHA

ROOT = "paper_nf_20261229_210100/M/external/"


def external_index(frozen, jobs):
    legacy = index(read(frozen / "legacy_media.csv"), "queue", "method", "seed", "scene")
    for r in jobs:
        if r["policy"] not in FAMILY or not r["final"]:
            continue
        row = dict(book=r["book"], queue=r["queue"], mode=r["policy"], seed=r["seed"],
                   scene=r["scene"], source=r["source"], success=r["success"], steps=r["steps"],
                   sensors=r["sensors"], trajectory_sha256=r["trajectory_sha256"])
        if r["source"] == "reuse":
            ref = legacy.pop((r["queue"], r["policy"], r["seed"], r["scene"]))
            check(r["evidence"] == ref["path"], "unmatched old media")
            r["video_sha256"] = ref["video_sha256"]
            row.update(episode=ref["path"], video=ref["video"], sensor_sha256=ref["sensor_sha256"],
                       request_index_sha256=ref["request_index_sha256"], visibility=ref["current_visibility"],
                       verification="historical_hash" if ref["video"] else "no_original_images")
        else:
            row.update(episode=ROOT+r["evidence"], video=ROOT+"media/"+r["book"]+"/video.mp4",
                       sensor_index_sha256=r["sensor_index_sha256"], video_frames=r["video_frames"], fps=20,
                       visibility="current_only", verification="decoded_h264_frame_count_and_pts")
        row["video_sha256"] = r["video_sha256"]
        check(bool(row["video"]) == bool(SHA.fullmatch(r["video_sha256"])), r["book"])
        for path in (row["episode"], row["video"]):
            check(not PurePosixPath(path).is_absolute() and ".." not in PurePosixPath(path).parts, "media location")
        yield row
    check(not legacy, "unreferenced prior observation")
