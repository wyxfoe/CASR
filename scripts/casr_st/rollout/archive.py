"""Validate ST requests and seal the original TacMind verdict before any media work."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from adaptive_tac_archive import GATES, SHAPES_PLAN, official, plan_arrays, reset_audit
from adaptive_tac_scenes import NATIVE_TASK, OBJECTS, compare_reset
from recog07_freeze_rollout_archive import ACTIONS, JOINTS, SCENE_KEYS, STATES, check_commands
from recog07_freeze_report_archive import hexadecimal
from recog07_freeze_rollout_io import SHAPES, encoded, hashes, now, publish, raw_arrays, sha_array
from tacmind_rollout import PREFIX, require

from .contract import PARENT, PROVENANCE, identity, indices, read


def verify_response(reply, key, t):
    """Check before using any prefix. Keep the renderer independent of training dependencies."""
    import torch

    values = plan_arrays(reply)
    gates = values["gates"]
    # A gate can still be nonzero when the historical residual is masked at t=0.
    parent = PARENT[key["mode"]]
    active = (parent == "D", parent == "NF", True)
    require(all(np.all(x >= 0) if used else np.all(x == -1)
                for x, used in zip(np.moveaxis(gates, -1, 0), active)), "wrong ST adaptive gates")
    # Exact CPU window_seed(0, ("recog/07", scene, t), "sample"). The CPU
    # scorer independently uses the frozen report implementation.
    raw = json.dumps((0, NATIVE_TASK, key["scene"], t, "sample")).encode()
    seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(16, 8, dtype=torch.float32, device="cpu", generator=gen)
    require(np.array_equal(noise.numpy(), values["noise"]), "unpaired Recog 07 noise")
    return values


def check_plans(folder, key, data, steps):
    requests = read(folder / "requests.json")
    with np.load(folder / "plans.npz", allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate plan array")
        plans = dict(f)
    ticks = range(0, steps, PREFIX)
    require(len(requests) == len(ticks) and np.array_equal(plans["t"], ticks)
            and np.array_equal(plans["target"], data["predicted_chunks"]), "wrong planning clock or targets")
    for k, shape in SHAPES_PLAN.items():
        require(plans[k].shape == (len(ticks), *shape), "wrong plan shape: " + k)
    for i, (r, t) in enumerate(zip(requests, ticks)):
        identity(r, key)
        expected = indices(t, key["mode"])
        require(all(r[k] == key[k] for k in PROVENANCE)
                and type(r["t"]) is int and r["t"] == t and r["time_s"] == t*.05
                and type(r["executed"]) is int and r["executed"] == min(steps-t, PREFIX)
                and encoded(r["noise_key"]) == encoded([0, NATIVE_TASK, key["scene"], t, "sample"])
                and encoded({k: r[k] for k in expected}) == encoded(expected),
                "wrong request time, prefix or history")
        observed = r["input_sha256"]
        require(set(observed) == {"state", "length", "rgb", "touch"}
                and all(hexadecimal(v) for v in observed.values())
                and r["wire_sha256"] == {k: v for k, v in observed.items() if k != "touch" or expected["uses_touch"]},
                "wrong policy input fingerprints")
        values = verify_response({k: v[i] for k, v in plans.items()}, key, t)
        require(all(np.isfinite(r[k]) and 0 <= r[k] == plans[k][i]
                    for k in ("pack_ms", "client_ms", "roundtrip_ms", "latency_ms"))
                and r["roundtrip_ms"] > 0
                and abs(r["pack_ms"]+r["client_ms"]-r["roundtrip_ms"]) < 1e-6,
                "inconsistent service clocks")
        require(r["input_sha256"]["state"] == sha_array(data["joints"][t])
                and r["input_sha256"]["length"] == sha_array(np.int64(min(t, 31)))
                and r["prediction_sha256"] == sha_array(values["target"])
                and r["noise_sha256"] == sha_array(values["noise"])
                and r["gates_sha256"] == sha_array(values["gates"]), "mismatched request digest")
    return {r["t"]: r for r in requests}


def trace(folder, key, row, report):
    """Use the frozen raw format and controller checks, with ST identities."""
    steps = row["steps"]
    tr, reset = (read(folder / name) for name in ("trace.json", "reset.json"))
    entered = read(folder / "reset_entered.json")
    require(entered["consumed"] is True, "missing physical entry")
    for record in (tr, reset, entered):
        identity(record, key)
        require(record["scene_seed"] == key["scene"] and record["train_seed"] == key["seed"]
                and all(record[k] == key[k] for k in PROVENANCE),
                "reset identity")
    require(all(tr[k] == v for k, v in reset.items())
            and all(tr[k] == key[k] for k in (*PROVENANCE, "layout", "upstream", "scenes_sha256",
                                               "code_sha256", "renderer_revision", "dispatched", "group"))
            and tr["steps"] == steps and tr["goal"] == row["goal_status"]
            and tr["score"] == report["success_contract"]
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
        require(len(f.files) == len(set(f.files)), "duplicate trajectory array")
        data = dict(f)
    for count, fields in ((steps+1, STATES), (steps, ACTIONS), ((steps+3)//4, {"predicted_chunks": (16, 8)})):
        for name, shape in fields.items():
            dtype = {"time": np.float64, "sim_step": np.int64, "success": np.bool_}.get(name, np.float32)
            require(data[name].dtype == dtype and data[name].shape == (count, *shape)
                    and np.isfinite(data[name]).all(), "invalid trajectory field " + name)
    np.testing.assert_array_equal(data["sim_step"], np.arange(steps+1)+tr["first_counter"])
    np.testing.assert_array_equal(data["time"], np.arange(steps+1)*.05)
    require(len(goals) == steps and goals[-1] == row["goal_status"]
            and all(g["success"] is False for g in goals[:-1])
            and np.array_equal(data["success"], [g["success"] for g in goals]), "goal sequence")
    for k in ("joints", "velocity", "robot_base", "ee", "objects", "destination"):
        require(np.asarray(tr["reset"][k]).shape == STATES[k] and np.isfinite(tr["reset"][k]).all(),
                "incomplete reset state " + k)
        np.testing.assert_array_equal(data[k][0], tr["initial"][k])
    check_commands(folder, data, tr, row)
    requests = check_plans(folder, key, data, steps)
    require(len(read(folder / "frames.json")) == steps+1, "incomplete raw frames")
    raw_arrays(folder, steps+1)
    return tr, goals, data, requests


def seal(folder, key, gaps, *, timing, began, previous):
    """The official verdict survives capture, geometry and postprocessing failures."""
    result = dict(**key, consumed=True, official_valid=False, archive_complete=False,
                  success=None, steps=None, reason=None, gaps=list(gaps), gate_order=GATES)
    try:
        report = read(folder / "results.json")
        row = official(report, key)
        result.update(official_valid=True, **{k: row[k] for k in ("success", "steps", "reason")})
        timing["native_loop_s"] = row["elapsed_seconds"]
        tr, _, data, requests = trace(folder, key, row, report)
        geometry = compare_reset(key["layout"], tr["reset"])
        result.update(frames=row["steps"]+1, requests=len(requests), geometry=geometry,
                      reset_audit=reset_audit(previous, folder, key, tr, data, requests, geometry))
        # Measured differences are retained for strict-subset audits, never exclusions.
    except Exception as exc:
        result["gaps"].append(f"{type(exc).__name__}: {exc}")
    start = time.perf_counter()
    try:
        result["sha256"] = hashes(folder)
    except Exception as exc:
        result["gaps"].append(f"hashes: {type(exc).__name__}: {exc}")
    timing.update(hash_s=time.perf_counter()-start, total_s=time.perf_counter()-began)
    result.update(archive_complete=not result["gaps"], finished=now(), timing=timing)
    publish(folder / ("completed.json" if result["archive_complete"] else "failed.json"), result)
    return result
