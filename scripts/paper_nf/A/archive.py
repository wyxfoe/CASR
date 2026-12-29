"""Retain native verdicts independently of archival success. CPU-only video and score export."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from adaptive_tac_archive import IDENTITY, official
from adaptive_tac_scenes import OBJECTS, compare_reset
from paper_nf.A.contract import COMPLETED, SPLIT, key
from recog07_freeze_rollout_archive import ACTIONS, JOINTS, SCENE_KEYS, STATES, check_commands
from recog07_freeze_rollout_io import SHAPES, hashes, now, publish, raw_arrays, sha_array
from tacmind_rollout import PREFIX, checksum, read, require

WEIGHTS = (
    "0c406c54469474e58e9b111bd5ca007e26578102bf8d62952c11d29bdbc5aff3",
    "a51df4799966a00128227e61dd1ab2b8f9ac2c407ed390383560858b4c5eef8d",
    "7766893ba58faeda933d4c2d4d9958d5df808ab804a89701c54f080c87cc3e44",
)


def identity(r):
    seed, scene = r["seed"], r["scene"]
    ids = key(seed, scene)
    require(all(r[k] == v for k, v in ids.items()) and r["train_seed"] == seed and r["scene_seed"] == scene
            and r["checkpoint_sha256"] == WEIGHTS[seed] and r["completed_sha256"] == COMPLETED[seed]
            and r["split_sha256"] == SPLIT, "unrecognized ACT identity")
    return {k: r[k] for k in (*IDENTITY, "config_hash", "normalization_sha256", "group")}


def plans(path, ids, z, n, frames):
    requests = read(path / "requests.json")
    ticks = list(range(0, n, PREFIX))
    with np.load(path / "plans.npz", allow_pickle=False) as f:
        plans = dict(f)
    require(len(requests) == len(ticks) and plans["t"].tolist() == ticks
            and np.array_equal(plans["target"], z["predicted_chunks"]), "ACT plans differ from trajectory")
    for i, (t, r) in enumerate(zip(ticks, requests)):
        require(identity(r) == ids and r["t"] == t and r["time_s"] == t*.05
                and r["executed"] == min(PREFIX, n-t) and r["uses_touch"] is True
                and r["rgb_indices"] == r["touch_indices"] == [t]
                and r["input_sha256"] == dict(frames[t]["sha256"], state=sha_array(z["joints"][t]))
                and r["prediction_sha256"] == sha_array(plans["target"][i])
                and 0 <= r["latency_ms"] == plans["latency_ms"][i] <= r["roundtrip_ms"]
                and r["roundtrip_ms"] == plans["roundtrip_ms"][i] < float("inf"), "invalid ACT request")
    return dict(zip(ticks, requests))


def trace(path, g, report, row):
    ids = identity(g)
    n = row["steps"]
    tr, reset, entered = (read(path / f) for f in ("trace.json", "reset.json", "reset_entered.json"))
    require(identity(tr) == identity(reset) == identity(entered) == ids and entered["consumed"] is True
            and all(tr[k] == v for k, v in reset.items()) and tr["steps"] == n
            and tr["score"] == report["success_contract"] and tr["goal"] == row["goal_status"]
            and tr["pre_reset"] is bool(row["terminated"] or row["truncated"])
            and tr["dt"] == .05 and tr["physics_dt"] == .01 and tr["decimation"] == 5
            and tr["alignment"]["matching_control_and_camera_episodes"] == 80
            and tuple(tr["joint_names"]) == JOINTS and tuple(tr["object_names"]) == OBJECTS[:3]
            and tuple(tr["scene_keys"]) == SCENE_KEYS and tr["quaternion"] == "wxyz"
            and tuple(Path(k).name for k in tr["filters"]) == OBJECTS[:3] and tr["destination"] == "bowl"
            and tr["shapes"] == {k: list(v) for k, v in SHAPES.items()}, "wrong ACT recording contract")
    goals = read(path / "goals.json")
    with np.load(path / "trajectory.npz", allow_pickle=False) as f:
        z = dict(f)
    for count, fields in ((n+1, STATES), (n, ACTIONS), ((n+3)//4, {"predicted_chunks": (16, 8)})):
        for name, shape in fields.items():
            dtype = {"time": np.float64, "sim_step": np.int64, "success": np.bool_}.get(name, np.float32)
            require(z[name].dtype == dtype and z[name].shape == (count, *shape)
                    and np.isfinite(z[name]).all(), "invalid trajectory field " + name)
    require(len(goals) == n and goals[-1] == tr["goal"] and not z["success"][:-1].any()
            and np.array_equal(z["success"], [x["success"] for x in goals])
            and np.array_equal(z["sim_step"], tr["first_counter"]+np.arange(n+1))
            and np.array_equal(z["time"], np.arange(n+1)*.05), "goal or time sequence")
    for name in ("joints", "velocity", "robot_base", "ee", "objects", "destination"):
        a = np.asarray(tr["reset"][name])
        require(a.shape == STATES[name] and np.isfinite(a).all() and np.array_equal(z[name][0], tr["initial"][name]),
                "reset mismatch " + name)
    check_commands(path, z, tr, row)
    geometry = compare_reset(g["layout"], tr["reset"])
    require(g["layout"]["scene"] == g["scene"] and geometry["matches"], "wrong nominal reset")
    frames = read(path / "frames.json")
    require(len(frames) == n+1 and set(raw_arrays(path, n+1)) == set(SHAPES), "missing raw ACT frames")
    for t, f in enumerate(frames):
        require(f["scene_seed"] == g["scene"] and f["sim_step"] == tr["first_counter"]+t and f["t"] == t
                and f["request_t"] == (t//PREFIX*PREFIX if t < n else None) and f["time_s"] == t*.05
                and set(f["sha256"]) == set(SHAPES), "ACT sensor clock")
    return tr, goals, z, plans(path, ids, z, n, frames), geometry


def seal(path, g, gaps):
    receipt = dict(g, consumed=True, official_valid=False, success=None, steps=None, reason=None,
                   archive_complete=False, gaps=list(gaps))
    try:
        report = read(path / "results.json")
        row = official(report, g)
        receipt.update(official_valid=True, **{k: row[k] for k in ("success", "steps", "reason")})
        _, _, _, requests, geometry = trace(path, g, report, row)
        receipt.update(frames=row["steps"]+1, requests=len(requests), geometry=geometry)
    except Exception as exc:
        receipt["gaps"].append(f"{type(exc).__name__}: {exc}")
    try:
        receipt.update(sha256=hashes(path))
    except Exception as exc:
        receipt["gaps"].append(f"hash: {exc}")
    receipt.update(archive_complete=not receipt["gaps"], finished=now())
    publish(path / ("completed.json" if receipt["archive_complete"] else "failed.json"), receipt)
    print("ACT_RECEIPT", g["seed"], g["scene"], receipt["official_valid"], receipt["success"],
          receipt["steps"], receipt["gaps"], flush=True)
    return receipt


def extract(path, out):
    import cv2
    from adaptive_tac_score import render, stages
    from recog07_freeze_report_trace import arrays, preprocess, trace_checks

    cv2.setNumThreads(1)
    require(not out.resolve().is_relative_to(path.resolve()), "never write inside a sealed episode")
    receipt = read(path / "completed.json")
    ids = identity(receipt)
    require(receipt["consumed"] is receipt["official_valid"] is receipt["archive_complete"] is True
            and not receipt["gaps"] and not (path / "failed.json").exists(), "unaccepted ACT archive")
    digest = hashes(path)
    sha = digest.pop("completed.json")
    require(digest == receipt["sha256"], "changed ACT evidence")
    report = read(path / "results.json")
    row = official(report, receipt)
    tr, goals, z, requests, geometry = trace(path, receipt, report, row)
    n = row["steps"]
    require(all(receipt[k] == row[k] for k in ("success", "steps", "reason"))
            and receipt["frames"] == n+1 and receipt["requests"] == len(requests)
            and receipt["geometry"] == geometry, "ACT receipt mismatch")
    trace_checks(arrays(path / "trajectory.npz", n), tr, goals)
    # These grayscale traces are only for the frozen stage analysis. ACT consumes raw RGB.
    views = raw_arrays(path, n+1)
    touch = np.stack([preprocess({k: a[t] for k, a in views.items()})[1] for t in range(n+1)])
    result = stages(z, goals, ids["mode"], requests, touch)
    result["episode"].update(ids, **{k: row[k] for k in ("success", "steps", "reason", "terminated", "truncated")})
    result.update(receipt_sha256=sha, native_sha256=digest["results.json"], official_valid=True,
                  reset=tr["reset"], initial=tr["initial"], geometry=geometry,
                  first=dict(input=requests[0]["input_sha256"], raw=read(path / "frames.json")[0]["sha256"]),
                  planning=dict(n=len(requests), window_ms=200, synchronous=True))
    out.mkdir(parents=True, exist_ok=False)
    # render() verifies every raw frame digest during composition, then decodes and checks every PTS.
    video = render(out / "video.mp4", [(path, result)])
    require(video["decoded_frames"] == n+1, "ACT video length")
    result["checks"].update(frames=n+1, verified_input_packets=len(requests), pixels_verified=True)
    publish(out / "score.json", result)
    publish(out / "video.json", video)
    summary = dict(ids, **{k: row[k] for k in ("success", "steps", "reason")}, receipt_sha256=sha,
                   official_valid=True, requests=len(requests), frames=n+1, video_sha256=video["sha256"],
                   score_sha256=checksum(out / "score.json"), trajectory_sha256=digest["trajectory.npz"],
                   sensor_index_sha256=digest["frames.json"], native_sha256=digest["results.json"])
    publish(out / "summary.json", summary)
    publish(out / "READY", hashes(out))
    print("ACT_EXTRACT_OK", summary, flush=True)
