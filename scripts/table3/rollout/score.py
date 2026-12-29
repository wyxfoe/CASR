"""Read-only CPU scoring of a single captured Table 3 scene, independent of Kit and the queue.

Use --media to publish score.json and video.mp4 together. Optional --archive
produces a verified tar.zst without deleting anything. --recover reads only
the original terminal and available physical evidence after a recording gap.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from adaptive_tac_archive import GATES, IDENTITY, official
from adaptive_tac_scenes import compare_reset
from adaptive_tac_score import compress, render, stages
from recog07_freeze_report_events import behavior
from recog07_freeze_report_trace import arrays, noise_hash, sensors, trace_checks
from recog07_freeze_rollout_io import encoded, hashes, publish, sync_dir
from tacmind_rollout import checksum, read, require

from .archive import trace
from .contract import CURRENT, PARENTS, PROVENANCE, SCENES_SHA256, identity, location


def accepted(folder, *, recover=False):
    require(folder.resolve(strict=True) == folder, "linked scene directory")
    completed, failed = (folder / name for name in ("completed.json", "failed.json"))
    require(not (completed.exists() and failed.exists()), "ambiguous receipts")
    path = failed if recover and failed.exists() else completed
    require(path.is_file() and not path.is_symlink(), "missing original receipt")
    receipt = read(path)
    identity(receipt)
    require(location(folder.parents[3], receipt) == folder
            and receipt["consumed"] is receipt["official_valid"] is True
            and receipt["gate_order"] == list(GATES)
            and receipt["scenes_sha256"] == SCENES_SHA256, "invalid Table 3 receipt")
    if not recover:
        require(receipt["archive_complete"] is True and not receipt["gaps"], "recording gap")
        files = hashes(folder)
        sha = files.pop(path.name)
        require(files == receipt["sha256"], "changed or incomplete scene file")
    else:
        sha = checksum(path)
        checked(folder, receipt, "results.json")
    report = read(folder / "results.json")
    row = official(report, receipt)
    require(all(receipt[k] == row[k] for k in ("steps", "reason", "success"))
            and receipt["success"] is row["success"], "receipt differs from official result")
    return receipt, report, row, sha


def checked(folder, receipt, name):
    path = folder / name
    require(path.is_file() and path.resolve() == path and receipt["sha256"][name] == checksum(path),
            "missing or changed evidence: " + name)
    return path


def result_fields(receipt, sha, row):
    episode = {k: receipt[k] for k in (*IDENTITY, *PROVENANCE, "group", "steps", "reason", "success")}
    episode.update(terminated=row["terminated"], truncated=row["truncated"])
    return dict(episode=episode, official_valid=True, receipt_sha256=sha,
                native_sha256=receipt["sha256"]["results.json"], source_sha256=checksum(Path(__file__)))


def recover_score(folder):
    """A verified trajectory can establish a lift without RGB. Never impute a missing lift."""
    receipt, report, row, sha = accepted(folder, recover=True)
    result = result_fields(receipt, sha, row)
    result.update(recovered=True, recording_gaps=receipt["gaps"], pixels_verified=False)
    try:
        tr = read(checked(folder, receipt, "trace.json"))
        identity(tr, receipt)
        require(tr["steps"] == row["steps"] and tr["goal"] == row["goal_status"]
                and tr["score"] == report["success_contract"], "unmatched physical record")
        goals = read(checked(folder, receipt, "goals.json"))
        data = arrays(checked(folder, receipt, "trajectory.npz"), row["steps"])
        trace_checks(data, tr, goals)
        metrics, events, objects = behavior(data, "vision" if receipt["mode"] == "V_CUR" else "NF")
        result["episode"].update(correct_lift=metrics["correct_lift"], target_lift_i=metrics["target_lift_i"])
        result.update(events=events, objects=objects, reset=tr["reset"], initial=tr["initial"])
    except (OSError, KeyError, ValueError, TypeError, AssertionError, IndexError) as exc:
        result["episode"].update(correct_lift=None, target_lift_i=None)
        result["lift_unknown"] = f"{type(exc).__name__}: {exc}"
    return result


def score(folder):
    """Reproduce the Adaptive event scorer with actual input indices and the native outcome."""
    start = time.perf_counter()
    receipt, report, row, sha = accepted(folder)
    tr, goals, data, requests = trace(folder, receipt, row, report)
    require(receipt["frames"] == row["steps"]+1 and receipt["requests"] == len(requests),
            "wrong frame or request count")
    for t, request in requests.items():
        require(request["noise_sha256"] == noise_hash(receipt["scene"], t), "unpaired FM noise")
    trace_checks(arrays(folder / "trajectory.npz", row["steps"]), tr, goals)
    geometry = compare_reset(receipt["layout"], tr["reset"])
    require(geometry == receipt["geometry"], "changed reset evidence")
    verified = time.perf_counter()
    touch, pixels = sensors(folder, tr, requests)
    decoded = time.perf_counter()
    mode = receipt["mode"]
    if mode in CURRENT:
        requests = {t: dict(r, rgb_indices=r["current_indices"]) for t, r in requests.items()}
    result = result_fields(receipt, sha, row)
    stage = stages(data, goals, PARENTS[mode], requests, touch)
    result["episode"].update(stage.pop("episode"))
    result.update(stage)
    result["checks"].update(pixels)
    clocks = {k: dict(zip(("p50", "p95"), np.percentile([r[k] for r in requests.values()], [50, 95]).tolist()))
              for k in ("pack_ms", "client_ms", "roundtrip_ms", "latency_ms")}
    result["planning"] = dict(n=len(requests), window_ms=200, synchronous=True, **clocks,
                              over_window=sum(r["roundtrip_ms"] > 200 for r in requests.values()))
    forces = {k: float(abs(data[k][0]).max()) for k in ("gel_force_w", "case_force_w")}
    first = dict(counter=tr["first_counter"], raw=read(folder / "frames.json")[0]["sha256"],
                 initial_force_max_abs_n=forces, input=requests[0]["input_sha256"],
                 noise_sha256=requests[0]["noise_sha256"])
    result.update(first=first, reset=tr["reset"], initial=tr["initial"], geometry=geometry,
                  pixels_verified=True, timing=dict(receipt_and_trace_s=verified-start,
                                                   pixels_s=decoded-verified, stages_s=time.perf_counter()-decoded))
    return result


def safe_destination(path, folder):
    require(path.is_absolute() and path == path.resolve() and not path.is_relative_to(folder)
            and not os.path.lexists(path), "occupied, linked or in-scene destination")
    path.parent.mkdir(parents=True, exist_ok=True)


def media(folder, path):
    """Publish a complete pair atomically. Recheck existing media after interrupted archiving."""
    from recog07_freeze_report_video import verify_video

    require(path == folder.parents[3] / "media" / folder.relative_to(folder.parents[2])
            and path == path.resolve(), "wrong media location")
    if path.exists():
        receipt, _, row, sha = accepted(folder)
        score_path, movie = path / "score.json", path / "video.mp4"
        require(not score_path.is_symlink() and not movie.is_symlink(), "linked media")
        result = read(score_path)
        identity(result["episode"], receipt)
        info = result["video"]
        require(result["receipt_sha256"] == sha and info["sha256"] == checksum(movie)
                and result["native_sha256"] == receipt["sha256"]["results.json"]
                and result["episode"]["success"] is row["success"]
                and result["episode"]["steps"] == row["steps"], "changed media")
        details = verify_video(movie, 1280, 720, row["steps"]+1)
        require(all(info[k] == v for k, v in details.items()), "video metadata mismatch")
        return result
    safe_destination(path, folder)
    result = score(folder)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "media"
        stage.mkdir()
        result["video"] = render(stage / "video.mp4", [(folder, result)])
        publish(stage / "score.json", result)
        stage.rename(path)
        sync_dir(path.parent)
    return result


def archive(folder, target):
    """Use the original Adaptive tar.zst round trip. The caller handles transport."""
    from adaptive_preserve import archive as preserve

    receipt, _, _, sha = accepted(folder)
    require(target.resolve() == target and not target.is_relative_to(folder)
            and target.name.endswith(".tar.zst"), "unsafe archive destination")
    expected = dict(receipt["sha256"], **{"completed.json": sha})
    digest = preserve(folder, target, expected)
    return dict(sha256=digest, bytes=target.stat().st_size, members=len(expected), verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("media", "score", "video", "zip", "archive"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    if args.media and (args.score or args.video):
        parser.error("--media supplies both --score and --video")
    if args.recover and (args.video or args.media or args.zip or args.archive):
        parser.error("--recover may only write a separate --score")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", 'set CUDA_VISIBLE_DEVICES=""')
    cv2.setNumThreads(1)
    folder = args.out.absolute()
    paths = [p.absolute() for p in (args.score, args.video, args.zip) if p]
    require(len(paths) == len(set(paths)), "duplicate output")
    for path in paths:
        safe_destination(path, folder)
    if args.media:
        result = media(folder, args.media.absolute())
    elif args.recover:
        result = recover_score(folder)
    else:
        result = score(folder)
        if args.video:
            result["video"] = render(args.video.absolute(), [(folder, result)])
    if args.zip:
        result["lossless_zip"] = compress(folder, args.zip.absolute(), result["receipt_sha256"])
    if args.score:
        publish(args.score.absolute(), result)
    if args.archive:
        result["archive"] = archive(folder, args.archive.absolute())
    print(encoded(result).decode().strip(), flush=True)
    if not args.recover:
        require(not any(result["checks"]["official_recheck_disagreements"].values()),
                "geometry disagrees with native monitor, inspect original verdict")


if __name__ == "__main__":
    main()
