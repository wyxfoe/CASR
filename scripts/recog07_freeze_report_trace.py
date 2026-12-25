"""Control, timing, four native sensors and request cross-checks for one accepted scene."""
from __future__ import annotations

from hashlib import sha256
import json

import cv2
import numpy as np

from recog07_freeze_report_archive import (
    IDENTITY, OFFSETS, SHAPES, TASK, bytehash, hexadecimal, parse, require, same_identity,
)
from recog07_freeze_report_events import CAPS, TARGET

JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
CAMERAS = ("agentview", "wristview")
PADS = ("gsmini_left", "gsmini_right")


def close(a, b, atol, reason):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0, atol=atol), reason)


def metadata(info, reset, tr, episode):
    for rec in (reset, tr):
        same_identity(rec, info)
        require(rec["task"] == TASK and rec["dt"] == .05 and rec["physics_dt"] == .01
                and rec["decimation"] == 5 and rec["quaternion"] == "wxyz", "clock or pose")
        require(rec["object_names"] == list(CAPS) and rec["destination"] == "bowl"
                and rec["scene_keys"] == [c if c != TARGET else "object" for c in CAPS]
                and [s.rsplit("/", 1)[-1] for s in rec["filters"]] == list(CAPS),
                "object/filter identity")
        require(rec["joint_names"] == JOINTS, "joint order")
        sc = rec["score"]
        require((sc["floor_tolerance_m"], sc["pose_window_s"], sc["max_position_drift_m"],
                 sc["max_orientation_drift_rad"], sc["stable_steps"]) == (.003, .5, .005, .1, 1),
                "native stability contract")
        require(len(sc["goals"]) == 3 and {g["ref_obj"] for g in sc["goals"]} == set(CAPS),
                "object goals")
        for goal in sc["goals"]:
            target = goal["ref_obj"] == TARGET
            require(goal["relationship"] == ("in" if target else "not_in")
                    and goal["target"] == "bowl" and goal["xy_threshold"] == .018
                    and (not target or goal["require_released"] is True), "native goal")
    for k in ("initial", "reset", "score", "filters", "first_counter", "arm_limits"):
        require(reset[k] == tr[k], f"metadata changed: {k}")
    require(tr["steps"] == info["steps"] == episode["steps"] and tr["goal"] == episode["goal_status"]
            and tr["pre_reset"] is bool(episode["terminated"] or episode["truncated"]),
            "terminal state or goal")


def arrays(path, steps):
    n, t, k = steps+1, steps, (steps+3)//4
    shapes = dict(time=(n,), sim_step=(n,), joints=(n, 9), velocity=(n, 9), robot_base=(n, 13),
                  ee=(n, 7), objects=(n, 3, 13), destination=(n, 13), actual_opening_m=(n,),
                  gel_force_w=(n, 5, 2, 3, 3), case_force_w=(n, 5, 2, 3, 3),
                  gel_net_w=(n, 5, 2, 3), case_net_w=(n, 5, 2, 3), raw_targets=(t, 8),
                  applied_targets=(t, 8), controller_command=(t, 8), arm_processed=(t, 7),
                  finger_processed=(t, 2), success=(t,), predicted_chunks=(k, 16, 8))
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files) and set(shapes) <= set(f.files), "trajectory fields")
        z = {key: f[key] for key in shapes}
    for key, shape in shapes.items():
        a = z[key]
        dtype = {"time": "d", "success": "?"}.get(key, "f")
        kind_ok = a.dtype.kind in "iu" if key == "sim_step" else a.dtype == dtype
        require(a.shape == shape and kind_ok and np.isfinite(a).all(), f"invalid {key}")
    for key in ("robot_base", "objects", "ee", "destination"):
        quat = z[key][..., 3:7].astype(float)
        require(np.all(abs(np.linalg.norm(quat, axis=-1)-1.) <= 1e-5), f"quaternion {key}")
    return z


def trace_checks(z, tr, goals):
    t = tr["steps"]
    require(np.array_equal(z["sim_step"], tr["first_counter"]+np.arange(t+1)), "sim steps")
    close(z["time"], np.arange(t+1)/20., 1e-10, "control time")
    for key in ("joints", "velocity", "robot_base", "objects", "destination", "ee"):
        require(np.array_equal(z[key][0], np.asarray(tr["initial"][key], dtype="f")),
                f"first state {key}")
    close(z["actual_opening_m"], z["joints"][:, 7:].sum(1), 1e-6, "observed finger sum")
    require(len(goals) == t and all(type(g["success"]) is bool for g in goals)
            and np.array_equal(z["success"], [g["success"] for g in goals])
            and not z["success"][:-1].any() and goals[-1] == tr["goal"], "per-step verdicts")
    raw, applied, command = (z[k] for k in ("raw_targets", "applied_targets", "controller_command"))
    require(np.array_equal(z["predicted_chunks"][:, :4].reshape(-1, 8)[:t], raw), "executed prefix")
    limits = np.asarray(tr["arm_limits"], dtype="f")
    require(limits.shape == (7, 2) and np.all(limits[:, 0] < limits[:, 1]), "arm limits")
    lo, hi = limits.T
    require(np.array_equal(np.clip(raw, np.r_[lo, -1.], np.r_[hi, 1.]), applied),
            "applied targets vs official clipping")
    close(z["arm_processed"], applied[:, :7], 3e-6, "processed arm")
    close(command[:, 7], applied[:, 7], 1e-6, "gripper controller")
    model = tr.get("contract", {})
    arm = model.get("joint_action")
    if arm:
        require(arm["arm_joint_names"] == JOINTS[:7] and arm["state_names"] == JOINTS
                and arm["observations"] == "pre-action", "controller order")
        close(limits, arm["arm_position_limits"], 3e-6, "native position limits")
        scale = np.asarray(arm["arm_scale"], dtype="f")
        offset = np.asarray(arm["arm_offset"], dtype="f")
        close(command[:, :7], (applied[:, :7]-offset)/scale, 6e-6, "arm controller")
    finger = model.get("gripper_action", {"joint_names": JOINTS[7:], "open": [.04]*2, "closed": [0.]*2})
    require(finger["joint_names"] == JOINTS[7:], "gripper order")
    op, cl = (np.asarray(finger[k], dtype="f") for k in ("open", "closed"))
    close(z["finger_processed"], cl+(op-cl)*(applied[:, 7:]+1)/2, 1e-6, "processed fingers")
    return dict(steps=t, arm_controller_verified=bool(arm),
                clipped_steps=int(np.any(raw != applied, axis=1).sum()))


def clipping(folder, z, ep):
    idx = np.flatnonzero(np.any(z["raw_targets"] != z["applied_targets"], axis=1))
    require(ep["action_clipping"]["clipped_steps"] == len(idx), "clipped count")
    name = f'seed{ep["seed"]:05d}_clipped_actions.npz'
    if not len(idx):
        require(not (folder / name).exists(), "unexpected clipping report")
        return
    with np.load(folder / name, allow_pickle=False) as f:
        require(np.array_equal(f["steps"], idx+1) and all(
            np.array_equal(f[key], z[key][idx]) for key in ("raw_targets", "applied_targets")),
            "clipping report differs")


def noise_hash(scene, t):
    """Independent CPU reconstruction of train_tacmind.noise(0, task, scene, t)."""
    import torch

    data = json.dumps((0, TASK, scene, t, "sample"), ensure_ascii=False).encode()
    seed = int.from_bytes(sha256(data).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return bytehash(torch.randn(16, 8, dtype=torch.float32, device="cpu", generator=generator).numpy())


def validate_requests(records, info, z):
    tmax = info["steps"]
    require(isinstance(records, list) and len(records) == (tmax+3)//4, "request count")
    out = {}
    for idx, r in enumerate(records):
        same_identity(r, info, IDENTITY[:4]+("policy_sha256",))
        t = idx*4
        require(type(r["t"]) is int and r["t"] == t and abs(r["time_s"]-t/20) <= 1e-10
                and r["executed"] == min(4, tmax-t), "request time or length")
        indices = r["rgb_indices"] + r["touch_indices"]
        require(all(type(i) is int for i in indices)
                and r["rgb_indices"] == [max(0, t+dt) for dt in OFFSETS[info["window"]]]
                and r["touch_indices"] == [max(0, i) for i in range(t-31, t+1)],
                "noncausal or wrong-window indices")
        require(r["prediction_sha256"] == bytehash(z["predicted_chunks"][idx])
                and r["input_sha256"]["state"] == bytehash(z["joints"][t])
                and all(hexadecimal(r["input_sha256"][k]) for k in ("rgb", "touch")),
                "prediction or state digest")
        require(r["noise_sha256"] == noise_hash(info["scene_seed"], t), "unpaired FM noise")
        require(math_is_positive(r["latency_ms"]), "invalid request latency")
        check_latents(r["tactile_stats"])
        out[t] = r
    return out


def check_latents(stats):
    """Two [64,8] continuous pre-position latent summaries, left then right."""
    require(isinstance(stats, list) and len(stats) == 2, "expected both pads")
    for s in stats:
        require(isinstance(s, dict) and type(s["mean"]) in (float, int) and np.isfinite(s["mean"])
                and type(s["nonzero"]) is int and 0 < s["nonzero"] <= 512
                and math_is_positive(s["variance"]) and math_is_positive(s["max_abs"])
                and hexadecimal(s["sha256"]), "invalid latent summary")


def math_is_positive(x):
    return type(x) in (int, float) and np.isfinite(x) and x > 0


def raw_views(folder, n, shapes):
    views = {}
    for name, shape in SHAPES.items():
        path = folder / "raw" / f"{name}.rgb"
        require(tuple(shapes[name]) == shape and path.resolve() == path
                and path.stat().st_size == n * int(np.prod(shape)), f"raw size or shape {name}")
        views[name] = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, *shape))
    return views


def preprocess(frame):
    rgb = np.stack([cv2.resize(frame[k], (256, 256), interpolation=cv2.INTER_AREA)
                    for k in CAMERAS])
    touch = np.stack([cv2.resize(cv2.cvtColor(frame[k], cv2.COLOR_RGB2GRAY), (16, 28),
                                 interpolation=cv2.INTER_AREA) for k in PADS])
    return rgb, touch


def sensors(folder, tr, requests):
    """Bounded memory. Every native byte, every input history, including padded t=0."""
    n = tr["steps"]+1
    records = parse((folder / "frames.json").read_bytes())
    require(isinstance(records, list) and len(records) == n, "native frame count")
    views = raw_views(folder, n, tr["shapes"])
    tactile = np.empty((n, 2, 28, 16), dtype=np.uint8)
    recent = {}
    seen = {name: set() for name in views}
    for i, f in enumerate(records):
        r = None if i == n-1 else 4*(i//4)
        require(f["scene_seed"] == tr["scene_seed"] and f["t"] == i
                and f["sim_step"] == tr["first_counter"]+i and abs(f["time_s"] - i/20) <= 1e-10
                and f["request_t"] == r and set(f["sha256"]) == set(views), "frame alignment")
        frame = {k: a[i] for k, a in views.items()}
        for k, a in frame.items():
            h = bytehash(a)
            require(h == f["sha256"][k], f"native frame digest {k} {i}")
            seen[k].add(h)
        recent[i], tactile[i] = preprocess(frame)
        recent.pop(i-32, None)
        if i in requests:
            req = requests[i]
            cameras = np.stack([recent[j] for j in req["rgb_indices"]])
            pads = tactile[req["touch_indices"]]
            require(bytehash(cameras) == req["input_sha256"]["rgb"]
                    and bytehash(pads) == req["input_sha256"]["touch"],
                    f"request pixels differ at {i}")
    return tactile, dict(frames=n, decoded_per_stream=n, verified_input_packets=len(requests),
                         unique_frames={k: len(v) for k, v in seen.items()})


def read_trace(folder, info, ep):
    def read(name):
        return parse((folder / name).read_bytes())
    start = read("reset_entered.json")
    same_identity(start, info)
    tr, goals = read("trace.json"), read("goals.json")
    metadata(info, read("reset.json"), tr, ep)
    z = arrays(folder / "trajectory.npz", info["steps"])
    diagnostics = trace_checks(z, tr, goals)
    clipping(folder, z, ep)
    return tr, goals, z, diagnostics
