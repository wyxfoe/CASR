"""Independent CPU predicates for archived development trajectories. No simulator imports."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .common import NA, QUEUE, SCENES, T, U, expect, material, require, sha
from .receipts import terminal

CONTRACT = "540468c665a1f4f8b61afe7a247a16d5d925e80c66e915a2aed2c843740e2cb1"
CAPS = ["cap_smooth", "cap_horizontal", "cap_crosshatch"]


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def rotation(wxyz):
    q = np.asarray(wxyz, dtype=np.float64)
    require(q.shape[-1] == 4 and (abs(np.linalg.norm(q, axis=-1)-1) < 1e-4).all(),
            "invalid pose quaternion")
    return Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])


def same_state(data, initial, shapes, n):
    for field, shape in shapes.items():
        a = data[field]
        require(a.shape == (n+1, *shape) and np.isfinite(a).all()
                and np.array_equal(a[0], initial[field]), f"initial state or shape {field}")


def prefix(data, task, method, n, success):
    uni = task == U
    stride, hz = (8, 60) if uni else (4, 20)
    flags = data["success"]
    require(flags.dtype == bool and flags.shape == (n+int(uni),) and not flags[:-1].any()
            and flags[-1] == success, "official first success disagrees with saved flags")
    ticks = data["physical" if uni else "sim_step"]
    require(ticks.shape == (n+1,) and np.all(np.diff(ticks) == (2 if uni else 1))
            and data["time"].shape == (n+1,)
            and np.allclose(data["time"], np.arange(n+1)/hz, atol=1e-12, rtol=0), "clock mismatch")
    chunks = data["predicted" if uni else "predicted_chunks"]
    issued = data["target" if uni else "raw_targets"]
    start = int(method == "diffusion")
    require(chunks.shape == (len(range(0, n, stride)), 16, 8) and np.isfinite(chunks).all()
            and np.array_equal(issued, chunks[:, start:start+stride].reshape(-1, 8)[:n]),
            "command prefix mismatch")
    return dict(frames=n+1, requests=len(chunks), prefix_start=start, prefix_length=stride)


def outcome(task, record):
    require(type(record["steps"]) is int and type(record["success"]) is bool, "terminal field types")
    terminal(task, record["success"], record["reason"], record["steps"])
    return dict(success=record["success"], reason=record["reason"], steps=record["steps"])


def uni_report(k, report, checkpoint):
    _, method, seed, scene = k
    status = outcome(U, report)
    surface = material(scene)
    goal = "orange" if surface == "rough" else "green"
    name = method + "_tactile" if method in {"act", "diffusion"} else method
    expect(report, task=U, train_seed=seed, scene=scene, policy=name, checkpoint=sha(checkpoint),
           choice=surface, goal=goal, clock_hz=60, physical_hz=120, force=False, max_steps=300,
           contact_initialization="official pre_move", prefix_start=int(method == "diffusion"),
           replans=(status["steps"]+7)//8)
    return dict(**status, choice=surface, goal=goal)


def local_pose(item, pad):
    frame = rotation(pad[3:7])[0]
    local = frame.inv().apply(item[:, :3].astype(float)-pad[:3])
    aligned = rotation(item[:, 3:7]).apply([0, 0, 1]) @ frame.apply([0, 0, 1])
    return local-[0, 0, .015], aligned


def uni_gate(item, pad):
    local, aligned = local_pose(item, pad)
    return (np.abs(local) < [.02, .02, .01]).all(axis=1) & (aligned > .965)


def uni_stage(data, goal, success):
    if success:
        return "success", "success"
    other = "orange" if goal == "green" else "green"
    item = data["item"]
    if uni_gate(item, data[other][0]).any():
        return "other_pad_pose_reached", "other_pad_pose_reached"
    xy = local_pose(item, data[goal][0])[0][:, :2]
    opposite = local_pose(item, data[other][0])[0][-1, :2]
    if (np.abs(xy) < .02).all(axis=1).any():
        detail = "above_or_near_target_without_valid_pose"
    elif np.linalg.norm(opposite) < np.linalg.norm(xy[-1]):
        detail = "ended_closer_to_other_pad"
    else:
        detail = "outside_target_xy"
    return "no_valid_pad_pose", detail


def uni_states(data, initial, result, metadata, controller, log):
    n = result["steps"]
    expect(initial, choice=result["choice"])
    same_state(data, initial, {"q": (9,), "item": (7,), "green": (7,), "orange": (7,), "ee": (7,),
                               "physical": (), "success": ()}, n)
    reached = uni_gate(data["item"], data[result["goal"]][0])
    require(np.array_equal(reached, data["success"]), "U1 pose gate mismatch")
    expect(metadata, result="success" if reached[-1] else "failed",
           cost_physics_step=int(data["physical"][-1]))
    require(np.array_equal(controller["physics"], data["physical"])
            and controller["adopted"].shape == (n+1, 9), "U1 controller clock")
    err = np.abs(controller["adopted"][1:]-data["target"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]])
    expect(log, arm_rad=float(err[:, :7].max()), finger_m=float(err[:, 7:].max()))
    stage, diagnostic = uni_stage(data, result["goal"], reached[-1])
    return dict(target_lift_i=NA, correct_lift=NA, target_slot=NA, permutation=NA, reset_linf_mm=NA,
                stage=stage, diagnostic=diagnostic)


def legacy(k):
    task, method, seed, scene = k
    return task == T and method == "act" and seed == 0 and QUEUE[scene] == "T1"


def recog_report(k, report, checkpoint):
    _, method, seed, scene = k
    scenes = list(SCENES["T1"]) if legacy(k) else [scene]
    mode = "act_tactile" if method == "act" else method
    expect(report, suite="tac_recog", task_id=7, backend="gsmini", status="completed",
           train_seed=seed, checkpoint_sha256=sha(checkpoint), model=mode, seeds=scenes,
           max_steps=552, replan_every_steps=4, control_hz=20., replan_hz=5.,
           success_timing="first_satisfied_control_step", score_type="nominal", score_complete=True,
           development_only=True, scene_reset="fresh_per_seed", episodes_requested=len(scenes),
           episodes_completed=len(scenes))
    require(hashlib.sha256(json.dumps(report["success_contract"], sort_keys=True).encode()).hexdigest()
            == CONTRACT, "Recog success contract changed")
    ends = report["episodes"]
    require([e["seed"] for e in ends] == scenes, "Recog scene identity")
    total = sum(e["success"] for e in ends)
    expect(report, successes=total, success_rate=total/len(scenes))
    row = ends[scenes.index(scene)]
    expect(row["perturbation"], enabled=False, kinds=[], object_scale=1.0)
    reason = ("shared task success monitor" if row["success"] else
              "environment termination" if row["terminated"] else
              "policy time limit" if row["truncated"] else "552-step evaluation limit")
    expect(row, status="completed", success=row["goal_status"]["success"], reason=reason)
    return outcome(T, row), row


def layout(reset, reference):
    # Recover the physical slots from pre-settle poses after subtracting common translation.
    xy = np.vstack([np.asarray(reset["objects"])[:, :2], reset["destination"][:2]])
    ref = np.array([[float(reference[f"{obj}_{axis}_m"]) for axis in "xy"] for obj in CAPS+["bowl"]])
    err = float(np.abs(xy-ref).max())
    require(err <= .0001, "Recog layout differs from sealed scene")
    base = np.array([[.05, -.05], [.17, -.05], [.11, .08]])
    offset = xy[3]-[.04, -.24]
    distances = np.linalg.norm(xy[:3, None, :]-offset-base, axis=2)
    order = "".join(map(str, distances.argmin(axis=1)))
    require(sorted(order) == list("012") and distances.min(axis=1).max() <= .0001, "Recog cap assignment")
    expect(reference, permutation=order, target_slot=order[1])
    return dict(target_slot=order[1], permutation=order, reset_linf_mm=1000*err)


def first_stable(released, positions, attitude):
    """A release must persist for ten complete 20 Hz intervals relative to one anchor."""
    anchor = None
    for i, free in enumerate(released):
        if not free:
            anchor = None
            continue
        if (anchor is None or np.linalg.norm(positions[i]-positions[anchor]) > .005
                or (attitude[anchor].inv()*attitude[i]).magnitude() > .1):
            anchor = i
        if i-anchor >= 10:
            return i
    return None


def first_lift(target, ee, loaded):
    mask = ((target[:, 2]-target[0, 2] >= .015) & loaded.any(axis=1)
            & (np.linalg.norm(target-ee[:, :3], axis=1) <= .06))
    for i in range(1, len(mask)-2):
        if mask[i] and mask[i+1] and mask[i+2]:
            return i
    return None


def recog_gates(data, goals):
    """Recompute the horizontal-cap geometry, release and stability from recorded states in m."""
    n = len(goals)
    caps, bowl = data["objects"], data["destination"]
    require(np.max(abs(bowl[:, 4:7])) <= 1e-6, "unexpected bowl rotation")
    axes = rotation(caps[..., 3:7]).as_matrix().reshape(n+1, 3, 3, 3)
    xyz = caps[..., :3].astype(float)
    center = xyz-bowl[:, None, :3]+.012*axes[..., :, 2]
    floor = center[..., 2]-abs(axes[..., 2, :]) @ [.0215, .0215, .012]
    inside = ((np.linalg.norm(center[..., :2], axis=2) <= .018)
              & (center[..., 2] <= .02816645) & (floor >= .00000195-.003))
    alone = inside[:, 1] & ~inside[:, 0] & ~inside[:, 2]
    alone[0] = False
    loaded = np.zeros((n+1, 5), dtype=bool)
    for name in ("gel_force_w", "case_force_w"):
        a = data[name]
        require(a.shape == (n+1, 5, 2, 3, 3) and np.isfinite(a).all(), "invalid contact state")
        loaded |= np.any(a[:, :, :, 1] != 0, axis=(2, 3))
    free = alone & ~loaded[:, -1]
    require(np.array_equal(alone[1:], ["target_released" in r for r in goals])
            and np.array_equal(free[1:], [r.get("target_released", False) for r in goals]),
            "Recog placement or release mismatch")
    held = first_stable(free, xyz[:, 1], rotation(caps[:, 1, 3:7]))
    require(held == (n if goals[-1]["success"] else None), "Recog stability mismatch")
    lift = first_lift(xyz[:, 1], data["ee"], loaded)
    stage = "success" if held is not None else "no_correct_lift" if lift is None else "lift_not_completed"
    return dict(target_lift_i=lift if lift is not None else NA, correct_lift=int(lift is not None),
                stage=stage, diagnostic=stage)


def recog_states(k, data, initial, trace, report, row, goals, reference):
    n = row["steps"]
    expect(trace, scene_seed=k[3], train_seed=k[2], mode=report["model"], steps=n,
           dt=.05, decimation=5, physics_dt=.01, object_names=CAPS, quaternion="wxyz",
           destination="bowl", score=report["success_contract"], goal=row["goal_status"])
    expect(initial, reset=trace["reset"], initial=trace["initial"])
    require(len(goals) == n and goals[-1] == row["goal_status"]
            and np.array_equal([g["success"] for g in goals], data["success"])
            and trace["first_counter"] == data["sim_step"][0], "Recog goal or time mismatch")
    same_state(data, trace["initial"], {"joints": (9,), "objects": (3, 13), "destination": (13,),
                                        "ee": (7,), "velocity": (9,), "robot_base": (13,)}, n)
    return dict(**layout(trace["reset"], reference), **recog_gates(data, goals))


def pose(data, task):
    """Private transient initial poses for measuring actual reset differences."""
    if task == U:
        items = np.stack([data[k][0, :7] for k in ("item", "green", "orange")])
        joints = data["q"][0]
    else:
        items = np.vstack([data["objects"][0, :, :7], data["destination"][0, :7]])
        joints = data["joints"][0]
    state = np.concatenate([joints, data["ee"][0], items.ravel()]).astype("<f8")
    return array_sha(state), (joints[:7].astype(float), items.astype(float))


def controller(data, trace, episode):
    """Check the native affine bridge, clipping and physical finger setpoints for Recog."""
    arm = trace["contract"]["joint_action"]
    hand = trace["contract"]["gripper_action"]
    limits = np.asarray(arm["arm_position_limits"], np.float32)
    require(limits.shape == (7, 2) and (limits[:, 0] < limits[:, 1]).all()
            and np.array_equal(limits, np.asarray(trace["arm_limits"], np.float32)), "inconsistent arm limits")
    raw, applied = data["raw_targets"], data["applied_targets"]
    bounds = np.vstack([limits, [-1., 1.]])
    require(np.array_equal(applied, np.clip(raw, *bounds.T)), "wrong control saturation")
    n = episode["steps"]
    cmd = data["controller_command"]
    require(cmd.shape == (n, 8) and np.array_equal(cmd[:, 7], applied[:, 7]), "controller clock or gripper")
    decoded = cmd[:, :7]*arm["arm_scale"] + arm["arm_offset"]
    for value in (decoded, data["arm_processed"]):
        require(value.shape == (n, 7) and (np.abs(value-applied[:, :7]) <= .000003).all(),
                "native arm command mismatch")
    finger = np.asarray(hand["closed"])+(1.+applied[:, 7:])*.5*(np.asarray(hand["open"])-hand["closed"])
    require(data["finger_processed"].shape == (n, 2)
            and np.max(np.abs(finger-data["finger_processed"])) <= 1e-7, "native finger command mismatch")
    changed = raw != applied
    indices = np.flatnonzero(changed.any(axis=1))
    expect(episode["action_clipping"], clipped_steps=len(indices), arm_steps=int(changed[:, :7].any(axis=1).sum()),
           gripper_steps=int(changed[:, 7].sum()))
    return indices
