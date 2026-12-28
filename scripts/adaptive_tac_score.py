"""CPU-only verification, native stage scores, and optional derivative media.

--out is a sealed scene directory. --score, --video and --zip always write
outside the scene. Keep the original even after a successful round trip.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np

from adaptive_tac_archive import GATES, IDENTITY, identity, official, trace
from adaptive_tac_scenes import TASK, compare_reset
from recog07_freeze_report_events import behavior, placement, tcp
from recog07_freeze_report_scale import movement
from recog07_freeze_report_trace import arrays, sensors, trace_checks
from recog07_freeze_rollout_io import (atomic_file, encoded, hashes, publish, raw_arrays, sync_dir)
from tacmind_rollout import checksum, read, require


def accepted(folder):
    receipt = read(folder / "completed.json")
    g = identity(receipt, receipt)
    require(folder == folder.resolve() and folder.parts[-4:] == (
        "rollout", TASK, f'{g["mode"]}_s{g["seed"]}', str(g["scene"])), "wrong output folder")
    require(receipt["consumed"] is receipt["official_valid"] is receipt["archive_complete"] is True
            and not receipt["gaps"] and not (folder / "failed.json").exists()
            and receipt["gate_order"] == list(GATES), "unsealed or invalid archive")
    digests = hashes(folder)
    receipt_hash = digests.pop("completed.json")
    require(digests == receipt["sha256"], "missing, additional or changed scene file")
    report = read(folder / "results.json")
    row = official(report, receipt)
    require(all(receipt[k] == row[k] for k in ("steps", "reason", "success"))
            and receipt["frames"] == row["steps"] + 1
            and receipt["requests"] == (row["steps"]+3)//4, "receipt differs from official result")
    return receipt, report, row, receipt_hash


def attribution(metrics, events):
    """A generated prefix may span a touch. Attribute the action to its issuing request."""
    first_tick = events[0]["first_touch_tick"] if events else None
    read_t = metrics["first_fusion_read_t"]
    r = metrics["selection_request_t"]
    if r is None:
        stage = "no_clear_selection"
    elif first_tick is None:
        stage = "no_confirmed_contact"
    elif 5*r < first_tick:
        stage = "issued_before_first_touch"
    elif not metrics["tactile_path"]:
        stage = "vision_only_after_touch"
    elif read_t is None:
        stage = "unknown_tactile_arrival"
    elif r < read_t:
        stage = "issued_before_readable_touch"
    else:
        stage = "issued_with_readable_touch"
    return dict(first_touch_tick=first_tick, selection_timing=stage,
                selection_after_read=(int(r >= read_t) if r is not None and read_t is not None else None))


def stages(z, goals, mode, requests, touch):
    """Reuse the frozen physical definitions. Keep missing and ambiguous events distinct."""
    fk = tcp(z)
    if mode == "NH":
        requests = {t: dict(r, rgb_indices=r["current_indices"]) for t, r in requests.items()}
    metrics, events, objects = behavior(z, "vision" if mode == "V" else mode,
                                        requests=requests, touch=touch, fk=fk)
    place, mismatches = placement(z, goals, metrics["target_lift_i"])
    metrics.update(place, **attribution(metrics, events))
    metrics.update(movement(z["arm_processed"], z["finger_processed"], z["joints"]))
    metrics["correct_lift_without_success"] = int(metrics["correct_lift"] and not goals[-1]["success"])
    metrics["no_clear_selection"] = int(metrics["selection_target"] in (None, -1))
    metrics["placement_den"] = metrics["correct_lift"]
    for name in ("rejection", "reexploration", "repeated"):
        metrics[name+"_ineligible"] = sum(e[name] is None for e in events)
    jumps = []
    for i in range(1, len(z["predicted_chunks"])):
        old, new = z["predicted_chunks"][i-1, 4], z["predicted_chunks"][i, 0]
        jumps.append(dict(t=i*4, arm_rewrite_mrad=float(abs(new[:7]-old[:7]).max())*1000,
                          gripper_rewrite=float(abs(new[7]-old[7]))))
    checks = dict(fk_um=fk["fk_um"], fk_urad=fk["fk_urad"], official_recheck_disagreements=mismatches)
    return dict(episode=metrics, events=events, objects=objects, checks=checks, replans=jumps)


def compare_state(left, right):
    """Strict recorded positions and orientations. Quaternion signs are equivalent."""
    diff = {}
    for name in ("joints", "velocity", "robot_base", "ee", "objects", "destination"):
        a, b = (np.asarray(row[name], dtype=float) for row in (left, right))
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
                "invalid reset field "+name)
        if name in ("joints", "velocity"):
            diff[name+"_max_abs"] = float(abs(a-b).max())
            continue
        qa, qb = a[..., 3:7], b[..., 3:7]
        sign = np.where((qa*qb).sum(axis=-1, keepdims=True) < 0, -1., 1.)
        diff[name+"_xyz_max_abs_m"] = float(abs(a[..., :3]-b[..., :3]).max())
        diff[name+"_quat_max_abs"] = float(abs(qa-sign*qb).max())
        if a.shape[-1] > 7:
            diff[name+"_velocity_max_abs"] = float(abs(a[..., 7:]-b[..., 7:]).max())
    diff["equal_robot_and_task_poses"] = all(diff[k] == 0 for k in (
        "joints_max_abs", "objects_xyz_max_abs_m", "objects_quat_max_abs",
        "destination_xyz_max_abs_m", "destination_quat_max_abs"))
    diff["equal_all_recorded_fields"] = all(value == 0 for k, value in diff.items()
                                                 if k.endswith(("abs", "abs_m")))
    return diff


def compare_pair(a, b):
    x, y = a["episode"], b["episode"]
    require(all(x[k] == y[k] for k in ("task", "seed", "scene")) and x["mode"] != y["mode"],
            "comparison requires different modes in the same seed/scene block")
    diffs = {k: compare_state(a[k], b[k]) for k in ("reset", "initial")}
    u, v = a["first"], b["first"]
    return dict(scene=x["scene"], seed=x["seed"], modes=[x["mode"], y["mode"]],
                receipt_sha256=[a["receipt_sha256"], b["receipt_sha256"]], **diffs,
                strict_pair=all(d["equal_robot_and_task_poses"] for d in diffs.values()),
                same_first_counter=u["counter"] == v["counter"],
                same_first_noise=u["noise_sha256"] == v["noise_sha256"],
                initial_force_max_abs_n=[u["initial_force_max_abs_n"], v["initial_force_max_abs_n"]],
                same_raw={k: u["raw"][k] == v["raw"][k] for k in u["raw"]},
                same_packet={k: u["input"][k] == v["input"][k] for k in u["input"]})


def score(folder, *, with_visibility=False):
    started = time.perf_counter()
    receipt, report, row, receipt_hash = accepted(folder)
    tr, goals, z, requests = trace(folder, receipt, row, report, check_noise=True)
    # The renderer performs only bounded native checks. Re-open the original
    # arrays with the separate CPU validator, including poses and controller units.
    checked = arrays(folder / "trajectory.npz", row["steps"])
    trace_checks(checked, tr, goals)
    geometry = compare_reset(receipt["layout"], tr["reset"])
    require(geometry == receipt["geometry"] and geometry["matches"], "wrong native reset")
    before_pixels = time.perf_counter()
    touch, pixels = sensors(folder, tr, requests)
    before_scoring = time.perf_counter()
    result = stages(z, goals, receipt["mode"], requests, touch)
    result["episode"].update({k: receipt[k] for k in (*IDENTITY, "group", "success", "reason", "steps")})
    result["episode"].update(terminated=row["terminated"], truncated=row["truncated"])
    result["checks"].update(pixels)
    before_visibility = time.perf_counter()
    if with_visibility:
        from adaptive_tac_visibility import visibility

        try:
            result["visibility"] = visibility(folder, tr, z, requests, result["episode"])
        except (ValueError, KeyError, IndexError, cv2.error) as exc:
            result["visibility"] = dict(status="insufficient_evidence", reason=str(exc))
    forces = {k: float(abs(z[k][0]).max()) for k in ("gel_force_w", "case_force_w")}
    first = dict(counter=tr["first_counter"], raw=read(folder / "frames.json")[0]["sha256"],
                 initial_force_max_abs_n=forces,
                 input=requests[0]["input_sha256"], noise_sha256=requests[0]["noise_sha256"])
    result.update(receipt_sha256=receipt_hash, initial=tr["initial"], reset=tr["reset"], geometry=geometry,
                  first=first,
                  official_valid=True, native_sha256=receipt["sha256"]["results.json"],
                  source_sha256=checksum(Path(__file__)),
                  timing=dict(receipt_and_trace_s=before_pixels-started,
                              pixels_s=before_scoring-before_pixels,
                              stages_s=before_visibility-before_scoring,
                              visibility_s=time.perf_counter()-before_visibility if with_visibility else None))
    return result


def source(folder, episode, receipt_hash):
    from recog07_freeze_report_video import Source

    n = episode["steps"]+1
    index = {f["t"]: f["sha256"] for f in read(folder / "frames.json")}
    require(sorted(index) == list(range(n)), "incomplete video source")
    key = SimpleNamespace(window="S"+str(episode["seed"]), mode=episode["mode"], scene=episode["scene"])
    return Source(key, n-1, episode["success"], raw_arrays(folder, n), index, receipt_hash)


def render(path, scenes):
    """Synchronize on native boundary i. A shorter scene holds its labelled terminal frame."""
    from recog07_freeze_report_video import encode

    require(1 <= len(scenes) <= 6, "one to six panels per video")
    keys = [row["episode"] for _, row in scenes]
    require(len({(k["scene"], k["seed"]) for k in keys}) == 1
            and len({k["mode"] for k in keys}) == len(keys), "unpaired comparison")
    panels = [source(folder, row["episode"], row["receipt_sha256"]) for folder, row in scenes]
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        movie = Path(temp) / "episode.mp4"
        details = encode(movie, panels, len(panels) > 1)
        with movie.open("rb") as f:
            os.fsync(f.fileno())
        os.link(movie, path)
        sync_dir(path.parent)
    return dict(**details, sha256=checksum(path), bytes=path.stat().st_size,
                panels=[dict(mode=k["mode"], seed=k["seed"], scene=k["scene"], steps=k["steps"],
                             receipt_sha256=row["receipt_sha256"]) for k, (_, row) in zip(keys, scenes)])


def compress(folder, path, receipt_hash):
    """Round-trip each member including its original relative path, without extraction."""
    expected = dict(read(folder / "completed.json")["sha256"], **{"completed.json": receipt_hash})
    with atomic_file(path) as out:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            for name in sorted(expected):
                file = folder / name
                require(file.resolve() == file and file.is_relative_to(folder), "invalid archive path")
                archive.write(file, name)
        out.flush()
        with zipfile.ZipFile(out, "r") as archive:
            require(archive.namelist() == sorted(expected), "wrong archive members")
            for name, digest in expected.items():
                h = hashlib.sha256()
                with archive.open(name) as f:
                    for data in iter(lambda: f.read(1 << 20), b""):
                        h.update(data)
                require(h.hexdigest() == digest, "lossless verification failed: "+name)
    return dict(sha256=checksum(path), bytes=path.stat().st_size, members=len(expected), verified=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--score", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--visibility", action="store_true", help="post-hoc target position evidence for --out")
    p.add_argument("--compare", type=Path, nargs="+", default=[])
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    folders = [f.absolute() for f in (args.out, *args.compare)]
    outputs = [f.absolute() for f in (args.score, args.video, args.zip) if f]
    require(len(set(outputs)) == len(outputs), "duplicate output")
    for path in outputs:
        require(path == path.resolve() and not path.exists() and
                all(not path.is_relative_to(folder) for folder in folders),
                "refusing indirect path, existing output or change to source")
        path.parent.mkdir(parents=True, exist_ok=True)
    result = score(folders[0], with_visibility=args.visibility)
    scenes = [(folders[0], result)]
    if args.compare:
        before = time.perf_counter()
        scenes.extend((f, score(f)) for f in folders[1:])
        result["pairs"] = [compare_pair(result, other) for _, other in scenes[1:]]
        result["timing"]["pair_verification_s"] = time.perf_counter()-before
    if args.video:
        before = time.perf_counter()
        result["video"] = render(args.video, scenes)
        result["timing"]["video_s"] = time.perf_counter()-before
    if args.zip:
        before = time.perf_counter()
        result["lossless_zip"] = compress(folders[0], args.zip, result["receipt_sha256"])
        result["timing"]["zip_with_verification_s"] = time.perf_counter()-before
    if args.score:
        publish(args.score, result)
    print(encoded(result if not args.score else result["episode"]).decode().strip())
    require(not any(any(r["checks"]["official_recheck_disagreements"].values()) for _, r in scenes),
            "geometry recheck disagrees with official monitor, retain and inspect both")


if __name__ == "__main__":
    main()
