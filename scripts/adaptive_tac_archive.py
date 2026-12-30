"""Common immutable receipts and plan checks for native adaptive Recog 07."""
from __future__ import annotations

from pathlib import Path
import re
import time

import numpy as np

from adaptive_tac_scenes import DUPLICATE_M, OBJECTS, compare_reset, key
from recog07_freeze_rollout_archive import ACTIONS, JOINTS, SCENE_KEYS, STATES, check_commands
from recog07_freeze_rollout_io import (MAX_STEPS, SENSORS, SHAPES, atomic_file, hashes,
                                      now, publish, raw_arrays, sha_array)
from tacmind_rollout import PREFIX, read, require

IDENTITY = ("task", "mode", "seed", "scene", "checkpoint_sha256", "revision")
SHAPES_PLAN = dict(target=(16, 8), gates=(20, 16, 3), noise=(16, 8))
GATES = ("gf", "gq", "gh")


def identity(reply, job):
    expected = key(job["mode"], job["seed"], job["scene"])
    require(all(type(reply[k]) is type(v) and reply[k] == v for k, v in expected.items())
            and re.fullmatch("[a-f0-9]{64}", reply["checkpoint_sha256"])
            and isinstance(reply["revision"], str) and reply["revision"].strip(),
            "worker identity mismatch")
    require(all(reply[k] == job[k] for k in IDENTITY if k in job), "unexpected worker or weights")
    return {k: reply[k] for k in IDENTITY}


def indices(t, mode):
    from scripts.casr_st.spec import PARENT, SAMPLING, current_only
    if mode in PARENT:
        from adaptive_sensors import window_indices
        rgb, touch, length = window_indices(t, visual_sampling=SAMPLING[mode])
        return dict(rgb_indices=rgb.tolist(), touch_indices=touch.tolist(), length=int(length),
                    current_indices=[t]*4, history_source_indices=[t]*4 if current_only(mode) else rgb[:-1].tolist(),
                    uses_touch=PARENT[mode] != "V")
    rgb = [max(0, t-age) for age in range(31, 0, -2)] + [t]
    # The wire packet is shared. NH encodes only its last row, V reads no pads.
    return dict(rgb_indices=rgb, touch_indices=[max(0, i) for i in range(t-31, t+1)],
                length=min(t, 31), current_indices=[t]*4,
                history_source_indices=[t]*4 if mode == "NH" else rgb[:-1],
                uses_touch=mode != "V")


def plan_arrays(reply):
    values = {}
    for name, shape in SHAPES_PLAN.items():
        x = reply[name]
        require(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.shape == shape
                and np.isfinite(x).all(), f"invalid worker {name}")
        values[name] = x.copy()
    gates = values["gates"]
    require(np.all((gates == -1) | ((gates >= 0) & (gates <= 1))), "invalid gate value")
    latency = float(reply["latency_ms"])
    require(np.isfinite(latency) and latency >= 0, "invalid worker latency")
    return dict(**values, latency_ms=latency)


def write_plans(folder, plans):
    if plans:
        with atomic_file(folder / "plans.npz") as f:
            np.savez_compressed(f, **{k: np.stack([p[k] for p in plans]) for k in plans[0]})


def official(report, g):
    from eval_tacmind import validate

    validate(report, [g["scene"]])
    require(report["suite"] == "tac_recog" and report["task_id"] == 7 and report["backend"] == "gsmini"
            and report["seeds"] == [g["scene"]] and report["seed_start"] == g["scene"]
            and report["episodes_requested"] == 1 and report["replan_every_steps"] == PREFIX
            and report["max_steps"] == MAX_STEPS and report["score_type"] == "nominal"
            and report["scene_reset"] == "fresh_per_seed" and report["train_seed"] == g["seed"]
            and report["model"] == g["mode"] and report["checkpoint_sha256"] == g["checkpoint_sha256"]
            and report["revision"] == g["revision"], "invalid official identity")
    row, = report["episodes"]
    expected = ("shared task success monitor" if row["success"] else
                "environment termination" if row["terminated"] else
                "policy time limit" if row["truncated"] else f"{MAX_STEPS}-step evaluation limit")
    require(row["reason"] == expected and type(row["steps"]) is int and 0 < row["steps"] <= MAX_STEPS
            and type(row["success"]) is bool and row["success"] is row["goal_status"]["success"]
            and row["perturbation"]["enabled"] is False and
            (row["success"] or row["terminated"] or row["truncated"] or row["steps"] == MAX_STEPS),
            "inconsistent terminal verdict")
    return row


def check_plans(folder, g, z, n, *, check_noise=False):
    requests = read(folder / "requests.json")
    with np.load(folder / "plans.npz", allow_pickle=False) as f:
        plans = dict(f)
    ticks = np.arange(0, n, PREFIX)
    require(len(requests) == len(ticks) and np.array_equal(plans["t"], ticks), "wrong planning clock")
    for k, shape in SHAPES_PLAN.items():
        require(plans[k].shape == (len(ticks), *shape), f"wrong {k} plan count")
    require(np.array_equal(plans["target"], z["predicted_chunks"]), "plan differs from trajectory")
    for i, r in enumerate(requests):
        t = int(ticks[i])
        data = plan_arrays({k: v[i] for k, v in plans.items()})
        require(identity(r, g) == {k: g[k] for k in IDENTITY}
                and r["t"] == t and r["time_s"] == t*.05 and r["executed"] == min(n-t, PREFIX)
                and all(r[k] == v for k, v in indices(t, g["mode"]).items())
                and np.isfinite(r["roundtrip_ms"]) and r["roundtrip_ms"] > 0
                and plans["roundtrip_ms"][i] == r["roundtrip_ms"]
                and data["latency_ms"] == r["latency_ms"], "wrong planning record")
        # Early receipts recorded a combined duration only. If either split
        # clock is present require both copies to reconcile to the total.
        if any(k in plans or k in r for k in ("pack_ms", "client_ms")):
            require(all(0 <= r[k] == plans[k][i] for k in ("pack_ms", "client_ms"))
                    and abs(r["pack_ms"]+r["client_ms"]-r["roundtrip_ms"]) < 1e-6,
                    "inconsistent planning clocks")
        require(r["input_sha256"]["state"] == sha_array(z["joints"][t])
                and r["input_sha256"]["length"] == sha_array(np.asarray(min(t, 31), np.int64))
                and r["prediction_sha256"] == sha_array(data["target"])
                and r["gates_sha256"] == sha_array(data["gates"])
                and r["noise_sha256"] == sha_array(data["noise"]), "plan data mismatch")
        if check_noise:
            from recog07_freeze_report_trace import noise_hash
            require(r["noise_sha256"] == noise_hash(g["scene"], t), "unpaired native FM noise")
    return {r["t"]: r for r in requests}


def trace(folder, g, row, report, *, check_noise=False):
    """No simulation imports. Leave full RGB reconstruction for the separate CPU pass."""
    n = row["steps"]
    tr, reset = (read(folder / k) for k in ("trace.json", "reset.json"))
    for r in (tr, reset, read(folder / "reset_entered.json")):
        require(identity(r, g) == {k: g[k] for k in IDENTITY} and r["scene_seed"] == g["scene"],
                "mismatched episode evidence")
    require(all(tr[k] == v for k, v in reset.items()) and tr["steps"] == n
            and tr["goal"] == row["goal_status"] and tr["score"] == report["success_contract"]
            and tr["dt"] == .05 and tr["physics_dt"] == .01 and tr["decimation"] == 5
            and tr["pre_reset"] is bool(row["terminated"] or row["truncated"])
            and tr["alignment"]["matching_control_and_camera_episodes"] == 80
            and tuple(tr["joint_names"]) == JOINTS and tuple(tr["object_names"]) == OBJECTS[:3]
            and tuple(tr["scene_keys"]) == SCENE_KEYS and tr["quaternion"] == "wxyz"
            and tuple(Path(k).name for k in tr["filters"]) == OBJECTS[:3]
            and tr["destination"] == "bowl" and tr["shapes"] == {k: list(v) for k, v in SHAPES.items()},
            "unexpected native recording contract")
    goals = read(folder / "goals.json")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as f:
        z = dict(f)
    for count, fields in ((n+1, STATES), (n, ACTIONS), ((n+3)//4, {"predicted_chunks": (16, 8)})):
        for name, shape in fields.items():
            dtype = {"time": np.float64, "sim_step": np.int64, "success": np.bool_}.get(name, np.float32)
            require(z[name].dtype == dtype and z[name].shape == (count, *shape)
                    and np.isfinite(z[name]).all(), "invalid trajectory field "+name)
    np.testing.assert_array_equal(z["sim_step"], np.arange(n+1)+tr["first_counter"])
    np.testing.assert_array_equal(z["time"], np.arange(n+1)*.05)
    require(len(goals) == n and goals[-1] == row["goal_status"]
            and all(g["success"] is False for g in goals[:-1])
            and np.array_equal(z["success"], [g["success"] for g in goals]), "goal sequence")
    for k in ("joints", "velocity", "robot_base", "ee", "objects", "destination"):
        require(np.asarray(tr["reset"][k]).shape == STATES[k] and np.isfinite(tr["reset"][k]).all(),
                "incomplete reset state")
        np.testing.assert_array_equal(z[k][0], tr["initial"][k])
    check_commands(folder, z, tr, row)
    requests = check_plans(folder, g, z, n, check_noise=check_noise)
    require(len(read(folder / "frames.json")) == n+1 and len(raw_arrays(folder, n+1)) == len(SENSORS),
            "incomplete raw frames")
    return tr, goals, z, requests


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


def reset_audit(previous, folder, g, tr, z, requests, geometry):
    """Compare to the first recorded reset per scene within this app.

    Retain compact snapshots outside the policy. No references to an environment,
    a history packet or the full trajectory survive. Differences are evidence,
    never grounds to retry, suppress a score or replace a seed.
    """
    scene = g["scene"]
    xy = np.array(geometry["reset_xy_m"])
    others = sorted(s for s, prior in previous.items() if s != scene
                    and abs(xy-prior["xy"]).max() <= DUPLICATE_M)
    forces = ("gel_force_w", "case_force_w", "gel_net_w", "case_net_w")
    current = dict(key={k: g[k] for k in IDENTITY}, xy=xy, reset=tr["reset"], initial=tr["initial"],
                   first_counter=tr["first_counter"], noise=requests[0]["noise_sha256"],
                   raw=read(folder / "frames.json")[0]["sha256"],
                   forces={k: sha_array(z[k][0]) for k in forces})
    report = dict(measured_duplicate_of=others, first_counter=current["first_counter"],
                  initial_force_max_abs_n={k: float(abs(z[k][0]).max()) for k in forces},
                  reference=None, strict_match=None)
    if scene not in previous:
        previous[scene] = current
    else:
        ref = previous[scene]
        diffs = {k: compare_state(ref[k], current[k]) for k in ("reset", "initial")}
        report.update(reference=ref["key"], **diffs,
                      strict_match=all(d["equal_robot_and_task_poses"] for d in diffs.values()),
                      same_first_counter=ref["first_counter"] == current["first_counter"],
                      same_first_noise=ref["noise"] == current["noise"],
                      same_initial_forces={k: ref["forces"][k] == current["forces"][k] for k in forces},
                      same_raw={k: ref["raw"][k] == current["raw"][k] for k in SENSORS})
    return report


def seal(folder, g, gaps, *, timing, began, previous=None):
    """Record the verdict even when a later archive check fails. Never allow silent replay."""
    before = time.perf_counter()
    receipt = dict(**g, consumed=True, official_valid=False, archive_complete=False, success=None,
                   steps=None, reason=None, gaps=list(gaps), gate_order=GATES)
    try:
        report = read(folder / "results.json")
        row = official(report, g)
        timing["native_loop_s"] = row["elapsed_seconds"]
        receipt.update(official_valid=True, **{k: row[k] for k in ("success", "steps", "reason")})
        tr, _, z, requests = trace(folder, g, row, report)
        geometry = compare_reset(g["layout"], tr["reset"])
        receipt.update(frames=row["steps"] + 1, requests=len(requests), geometry=geometry)
        receipt["reset_audit"] = reset_audit({} if previous is None else previous, folder, g, tr,
                                             z, requests, geometry)
        require(geometry["matches"], "measured reset does not match generated scene")
    except Exception as exc:
        receipt["gaps"].append(f"{type(exc).__name__}: {exc}")
    start_hash = time.perf_counter()
    digest = hashes(folder)
    end_hash = time.perf_counter()
    timing.update(trace_check_s=start_hash-before, hash_s=end_hash-start_hash, total_s=end_hash-began)
    receipt.update(archive_complete=not receipt["gaps"], sha256=digest, finished=now(), timing=timing)
    publish(folder / ("completed.json" if receipt["archive_complete"] else "failed.json"), receipt)
    return receipt
