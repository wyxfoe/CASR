"""Verify and seal exactly one Recog 07 scene. No simulation or inference."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from recog07_freeze_common import (MODES, PROJECT, SCENES, TASK, WINDOWS, frames, history,
                                   pack_history, require)
from recog07_freeze_dispatch import IDENTITY, valid_hash
from recog07_freeze_rollout_io import (MAX_STEPS, SHAPES, check_frames, hashes, now, observation,
                                      pixel_row, publish, sha_array)
from tacmind_rollout import preprocess, read

OBJECTS = ("cap_smooth", "cap_horizontal", "cap_crosshatch")
SCENE_KEYS = ("cap_smooth", "object", "cap_crosshatch")
JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8)) + ("panda_finger_joint1", "panda_finger_joint2")
STATES = dict(joints=(9,), velocity=(9,), robot_base=(13,), ee=(7,), objects=(3, 13),
              destination=(13,), gel_force_w=(5, 2, 3, 3), case_force_w=(5, 2, 3, 3),
              gel_net_w=(5, 2, 3), case_net_w=(5, 2, 3), actual_opening_m=(), sim_step=(), time=())
ACTIONS = dict(raw_targets=(8,), applied_targets=(8,), controller_command=(8,), arm_processed=(7,),
               finger_processed=(2,), success=())


def identity(grant):
    row = {k: grant[k] for k in (*IDENTITY, "policy_sha256", "task", "project")}
    require(row["project"] == PROJECT and row["task"] == TASK and row["window"] in WINDOWS
            and row["mode"] in MODES and type(row["train_seed"]) is int and row["train_seed"] == 0
            and type(row["scene_seed"]) is int and row["scene_seed"] in SCENES
            and valid_hash(row["policy_sha256"]) and valid_hash(row["grant_id"], 32)
            and valid_hash(row["git"], 40), "bad scene identity")
    return row


def outcome(report, g):
    """A recorded, completed native verdict remains evidence if later archiving fails."""
    scene = g["scene_seed"]
    require(report["seeds"] == [scene] and report["seed_start"] == scene
            and report["episodes_requested"] == 1 and report["suite"] == "tac_recog"
            and report["task_id"] == 7 and report["backend"] == "gsmini"
            and report["control_hz"] == 20 and report["replan_hz"] == 5 and report["replan_every_steps"] == 4
            and report["max_steps"] == MAX_STEPS and report["score_type"] == "nominal"
            and report["scene_reset"] == "fresh_per_seed" and report["train_seed"] == 0
            and report["model"] == g["mode"] and report["window"] == g["window"]
            and report["checkpoint_sha256"] == g["policy_sha256"], "invalid native report identity")
    rows = report["episodes"]
    require(report["score_complete"] is True and report["status"] == "completed"
            and report["episodes_completed"] == len(rows) == 1, "expected one complete native verdict")
    row = rows[0]
    require(row["seed"] == scene and row["status"] == "completed"
            and type(row["steps"]) is int and 0 < row["steps"] <= MAX_STEPS
            and type(row["success"]) is bool and row["success"] is row["goal_status"]["success"]
            and report["successes"] == int(row["success"]) and row["perturbation"]["enabled"] is False
            and row["reason"], "unknown official result")
    reason = ("shared task success monitor" if row["success"] else
              "environment termination" if row["terminated"] else
              "policy time limit" if row["truncated"] else f"{MAX_STEPS}-step evaluation limit")
    require(row["reason"] == reason and (row["success"] or row["terminated"]
            or row["truncated"] or row["steps"] == MAX_STEPS), "inconsistent terminal reason")
    return row


def check_commands(folder, a, trace, row):
    raw, applied = a["raw_targets"], a["applied_targets"]
    t = row["steps"]
    np.testing.assert_array_equal(a["predicted_chunks"][:, :4].reshape(-1, 8)[:t], raw)
    contract = trace["contract"]["joint_action"]
    limits = np.array(trace["arm_limits"], dtype="f")
    require(limits.shape == (7, 2) and np.all(limits[:, 0] < limits[:, 1]), "wrong limits")
    np.testing.assert_array_equal(limits, np.array(contract["arm_position_limits"], dtype="f"))
    np.testing.assert_array_equal(applied[:, :7], np.clip(raw[:, :7], *limits.T))
    np.testing.assert_array_equal(applied[:, 7], np.clip(raw[:, 7], -1, 1))
    np.testing.assert_array_equal(a["controller_command"][:, 7], applied[:, 7])
    decoded = (a["controller_command"][:, :7] * np.array(contract["arm_scale"], dtype="f")
               + np.array(contract["arm_offset"], dtype="f"))
    np.testing.assert_allclose(decoded, applied[:, :7], atol=3e-6, rtol=0)
    np.testing.assert_allclose(a["arm_processed"], applied[:, :7], atol=3e-6, rtol=0)
    gripper = trace["contract"]["gripper_action"]
    closed, opened = (np.array(gripper[k], dtype="f") for k in ("closed", "open"))
    target = closed + (applied[:, 7:] + 1) * .5 * (opened - closed)
    np.testing.assert_allclose(a["finger_processed"], target, atol=1e-7, rtol=0)
    clip = row["action_clipping"]
    mask = raw != applied
    ids = np.flatnonzero(mask.any(axis=1))
    require((clip["clipped_steps"], clip["arm_steps"], clip["gripper_steps"]) ==
            (len(ids), mask[:, :7].any(axis=1).sum(), mask[:, 7].sum()), "clipping counts")
    if len(ids):
        path = folder / f"seed{row['seed']:05d}_clipped_actions.npz"
        require(Path(clip["file"]).name == path.name, "wrong clipping file")
        with np.load(path, allow_pickle=False) as c:
            np.testing.assert_array_equal(c["steps"], ids + 1)
            for k in ("raw_targets", "applied_targets"):
                np.testing.assert_array_equal(c[k], a[k][ids])


def check_requests(folder, g, a, trace, t):
    requests = read(folder / "requests.json")
    require(len(requests) == len(a["predicted_chunks"]), "missing replan")
    streams = check_frames(folder, read(folder / "frames.json"), g["scene_seed"], t,
                           trace["first_counter"])
    buf = deque(maxlen=32)
    for i in range(t):
        images = {k: v if v.flags.writeable else v.copy() for k, v in pixel_row(streams, i).items()}
        buf.append(preprocess(observation(a["joints"][i], images)))
        if i % 4:
            continue
        r = requests[i // 4]
        require(identity(r) == g and r["t"] == i and r["time_s"] == i * .05
                and r["executed"] == min(t - i, 4) and np.isfinite(r["latency_ms"])
                and r["latency_ms"] > 0 and valid_hash(r["noise_sha256"]), "wrong request identity")
        require(r["rgb_indices"] == frames(i, g["window"]).tolist()
                and r["touch_indices"] == history(i).tolist(), "wrong history indices")
        packet = pack_history(buf, g["window"])
        require(r["input_sha256"] == {k: sha_array(v) for k, v in packet.items()}
                and r["prediction_sha256"] == sha_array(a["predicted_chunks"][i // 4]),
                "raw observation or prediction does not match worker")
        stats = r["tactile_stats"]
        require(len(stats) == 2 and all(valid_hash(x["sha256"]) and 0 < x["nonzero"] <= 512
                and np.isfinite([x["mean"], x["variance"], x["max_abs"]]).all()
                and x["variance"] > 0 and x["max_abs"] > 0 for x in stats), "incomplete AE statistics")


def check_trace(folder, g, row, report):
    t, seed = row["steps"], row["seed"]
    trace, reset = read(folder / "trace.json"), read(folder / "reset.json")
    require(identity(reset) == identity(trace) == identity(read(folder / "reset_entered.json")) == g
            and all(trace[k] == v for k, v in reset.items())
            and trace["steps"] == t and trace["goal"] == row["goal_status"]
            and trace["score"] == report["success_contract"] and trace["dt"] == .05
            and trace["physics_dt"] == .01 and trace["decimation"] == 5
            and trace["pre_reset"] is bool(row["terminated"] or row["truncated"])
            and isinstance(trace["terms"], list) and trace["destination"] == "bowl"
            and trace["alignment"]["matching_control_and_camera_episodes"] == 80
            and tuple(trace["object_names"]) == OBJECTS and tuple(trace["scene_keys"]) == SCENE_KEYS
            and tuple(trace["joint_names"]) == JOINTS and trace["quaternion"] == "wxyz"
            and tuple(Path(k).name for k in trace["filters"]) == OBJECTS
            and trace["shapes"] == {k: list(v) for k, v in SHAPES.items()}, "trace contract")
    goals = read(folder / "goals.json")
    require(len(goals) == t and goals[-1] == row["goal_status"]
            and all(x["success"] is False for x in goals[:-1]), "goal sequence")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as f:
        a = dict(f)
    for n, group in ((t + 1, STATES), (t, ACTIONS), ((t + 3) // 4, {"predicted_chunks": (16, 8)})):
        for k, shape in group.items():
            dtype = {"time": "float64", "success": "bool", "sim_step": "int64"}.get(k, "float32")
            require(a[k].dtype == dtype and a[k].shape == (n, *shape) and np.isfinite(a[k]).all(),
                    f"invalid {k} dimensions or values")
    np.testing.assert_array_equal(a["sim_step"], np.arange(t + 1) + trace["first_counter"])
    np.testing.assert_array_equal(a["time"], np.arange(t + 1) * .05)
    np.testing.assert_array_equal(a["success"], [goal["success"] for goal in goals])
    np.testing.assert_allclose(a["actual_opening_m"], a["joints"][:, 7:].sum(1), rtol=0, atol=1e-8)
    for k in ("joints", "velocity", "robot_base", "ee", "objects", "destination"):
        init = np.array(trace["reset"][k])
        require(init.shape == STATES[k] and np.isfinite(init).all(), f"invalid reset {k}")
        np.testing.assert_array_equal(a[k][0], trace["initial"][k])
    check_commands(folder, a, trace, row)
    check_requests(folder, g, a, trace, t)
    return dict(scene_seed=seed, frames=t + 1, commands=t, requests=(t + 3) // 4,
                success=row["success"], reason=row["reason"])


def verify(folder, grant):
    from eval_tacmind import validate

    g = identity(grant)
    report = read(folder / "results.json")
    row = outcome(report, g)
    validate(report, [g["scene_seed"]])
    return check_trace(folder, g, row, report)


def seal(folder, grant, gaps):
    """Separate native success/failure from infrastructure or archival errors."""
    g = identity(grant)
    issues = list(gaps)
    receipt = dict(**g, schema_version=1, consumed=True, official_valid=False, success=None,
                   steps=None, reason=None, archive_complete=False, gaps=issues)
    require(not any((folder / f).exists() for f in ("completed.json", "failed.json")), "already sealed")
    try:
        row = outcome(read(folder / "results.json"), g)
        receipt.update(official_valid=True, success=row["success"], steps=row["steps"], reason=row["reason"])
        receipt["checks"] = verify(folder, g)
        receipt["archive_complete"] = True
    except Exception as exc:
        issues.append(f"{type(exc).__name__}: {exc}")
    if issues:
        receipt["error"] = " | ".join(issues)
    receipt.update(sha256=hashes(folder), finished=now())
    publish(folder / ("failed.json" if issues else "completed.json"), receipt)
    return receipt


def audit(folder):
    require(not (folder / "failed.json").exists(), "scene has a failure receipt")
    receipt = read(folder / "completed.json")
    g = identity(receipt)
    require(folder.parts[-4:] == (g["window"], g["mode"], "s0", f"scene_{g['scene_seed']}")
            and receipt["consumed"] is True and receipt["official_valid"] is True
            and receipt["archive_complete"] is True and not receipt["gaps"], "wrong scene or status")
    files = hashes(folder)
    del files["completed.json"]
    require(files == receipt["sha256"], "invalid scene file coverage or digest")
    info = verify(folder, g)
    # Independent offline check. The simulator never imports the trainer or generates noise.
    from train_tacmind import noise
    for r in read(folder / "requests.json"):
        expected = noise(0, TASK, g["scene_seed"], r["t"]).numpy()
        require(r["noise_sha256"] == sha_array(expected), "unpaired sampling noise")
    require(info == receipt["checks"] and info["success"] is receipt["success"]
            and info["commands"] == receipt["steps"] and info["reason"] == receipt["reason"],
            "inconsistent final receipt")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scene-dir", type=Path, required=True)
    print("VERIFIED", audit(parser.parse_args().scene_dir))
