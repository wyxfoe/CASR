"""CPU-only receipt, controller, video and optional lossless archive readback.

No original file is created or changed. Detached raw buffers are accounted
for separately. Without an archive, missing raw buffers are never certified.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from adaptive_preserve import verify_tar
from adaptive_tac_archive import GATES, IDENTITY, official
from adaptive_tac_scenes import compare_reset
from recog07_freeze_report_events import behavior
from recog07_freeze_report_trace import arrays, noise_hash, trace_checks
from recog07_freeze_report_video import verify_video
from recog07_freeze_rollout_io import SENSORS, encoded, hashes
from tacmind_rollout import checksum, require

from .archive import check_plans
from .contract import PROVENANCE, read
from .score import assignment


def verify(folder, media, archive=None, archive_sha256=None):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", 'set CUDA_VISIBLE_DEVICES=""')
    require(folder.resolve(strict=True) == folder and media.resolve(strict=True) == media
            and media == folder.parents[3] / "media" / folder.relative_to(folder.parents[2]),
            "misplaced or linked episode")
    receipt = read(folder / "completed.json")
    assignment(folder, receipt)
    require(receipt["consumed"] is receipt["archive_complete"] is receipt["official_valid"] is True
            and receipt["gate_order"] == list(GATES) and not receipt["gaps"], "invalid receipt")
    digest = checksum(folder / "completed.json")
    expected = dict(receipt["sha256"], **{"completed.json": digest})
    raw = {"raw/" + name + ".rgb" for name in SENSORS}
    require({k for k in expected if k.startswith("raw/")} == raw, "incomplete sensor index")
    actual = hashes(folder)
    status = "local"
    if set(actual).isdisjoint(raw):
        status = "indexed_only"
        require(actual == {k: v for k, v in expected.items() if k not in raw},
                "changed compact receipt")
    else:
        require(actual == expected, "partially missing or changed evidence")
    require((archive is None) == (archive_sha256 is None), "archive and its SHA are required together")
    if archive is not None:
        require(archive.resolve(strict=True) == archive and archive.is_file()
                and checksum(archive) == archive_sha256, "archive digest mismatch")
        verify_tar(archive, expected)
        status = "archive_verified"

    report = read(folder / "results.json")
    native = official(report, receipt)
    steps = native["steps"]
    require(receipt["steps"] == steps and receipt["success"] is native["success"]
            and receipt["reason"] == native["reason"] and receipt["frames"] == steps+1,
            "native terminal mismatch")
    data = arrays(folder / "trajectory.npz", steps)
    trace = read(folder / "trace.json")
    trace_checks(data, trace, read(folder / "goals.json"))
    requests = check_plans(folder, receipt, data, steps)
    require(receipt["requests"] == len(requests)
            and all(r["noise_sha256"] == noise_hash(receipt["scene"], t) for t, r in requests.items()),
            "noise or planning receipt mismatch")
    metrics, _, _ = behavior(data, "D")
    score = read(media / "score.json")
    ep = score["episode"]
    require(score["receipt_sha256"] == digest and score["native_sha256"] == expected["results.json"]
            and score["pixels_verified"] is score["official_valid"] is True
            and score["checks"]["verified_input_packets"] == len(requests)
            and trace["renderer"] == receipt["renderer"]
            and score["reset"] == trace["reset"] and score["initial"] == trace["initial"]
            and score["geometry"] == receipt["geometry"] == compare_reset(receipt["layout"], trace["reset"])
            and all(ep[k] == receipt[k] for k in (*IDENTITY, *PROVENANCE, "steps", "reason", "group"))
            and ep["success"] is native["success"]
            and all(ep[k] == metrics[k] for k in ("correct_lift", "target_lift_i", "selection_target")),
            "score and raw terminal/trajectory differ")

    video = media / "video.mp4"
    require(video.is_file() and not video.is_symlink(), "missing or linked media")
    info = score["video"]
    panel, = info["panels"]
    require(info["sha256"] == checksum(video) and info["bytes"] == video.stat().st_size
            and all(panel[k] == ep[k] for k in ("scene", "mode", "seed", "steps"))
            and panel["receipt_sha256"] == digest, "video integrity")
    details = verify_video(video, 1280, 720, steps+1)
    require(all(info[k] == v for k, v in details.items()), "video metadata")
    return dict(**{k: ep[k] for k in (*IDENTITY, "success", "steps", "reason", "correct_lift")},
                renderer=receipt["renderer"]["name"], requests=len(requests), receipt_sha256=digest, score_sha256=checksum(media / "score.json"),
                movie_sha256=info["sha256"], raw_evidence=status,
                archive_sha256=archive_sha256, archive_members_verified=len(expected) if archive else None,
                **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--archive-sha256")
    args = parser.parse_args()
    result = verify(args.out.absolute(), args.media.absolute(),
                    args.archive.absolute() if args.archive else None, args.archive_sha256)
    print(encoded(result).decode().strip())


if __name__ == "__main__":
    main()
