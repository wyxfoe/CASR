"""Reconstruct terminal predicates from stored states. No policy or simulator imports."""

import hashlib
import json

import numpy as np

from .common import ACT, DP, TAC, UNI, check, digest, read_json, require, verdict

# Canonical JSON of the nominal Recog 07 success contract (sorted keys, default separators).
CONTRACT = "540468c665a1f4f8b61afe7a247a16d5d925e80c66e915a2aed2c843740e2cb1"
CAPS = ["cap_smooth", "cap_horizontal", "cap_crosshatch"]


def rotations(q):
    """World axes of the object frame, from wxyz quaternions."""
    q = q.astype(float)
    length = np.linalg.norm(q, axis=-1, keepdims=True)
    require(np.all(np.abs(length - 1) < 1e-4), "invalid pose quaternion")
    w, x, y, z = np.moveaxis(q / length, -1, 0)
    matrix = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return np.moveaxis(matrix, (0, 1), (-2, -1))


def first_stable(released, position, rotation):
    """The current state becomes the new anchor after a gap or excess drift."""
    start = None
    for i in np.flatnonzero(released):
        if (start is None or not released[i-1]
                or np.linalg.norm(position[i] - position[start]) > 5
                or (np.sum(rotation[i] * rotation[start]) - 1) / 2 < np.cos(0.1)):
            start = i
        if i - start >= 10:
            return int(i)
    return None


def tac_states(data, goals):
    """Recheck all three caps, release and the 0.5 s stability window in mm."""
    n = len(goals)
    bowl, caps = data["destination"], data["objects"]
    require(caps.shape == (n+1, 3, 13) and bowl.shape == (n+1, 13)
            and np.isfinite(caps).all() and np.isfinite(bowl).all()
            and np.all(np.abs(bowl[:, 4:7]) <= 1e-6), "Recog state layout")
    axes = rotations(caps[:, :, 3:7])
    xyz = caps[:, :, :3].astype(float) * 1000
    centers = xyz - bowl[:, None, :3].astype(float) * 1000 + 12 * axes[..., 2]
    bottom = centers[..., 2] - np.abs(axes[:, :, 2, :]) @ [21.5, 21.5, 12]
    inside = ((np.linalg.norm(centers[..., :2], axis=2) <= 18)
              & (centers[..., 2] <= 28.16645) & (bottom >= 0.00195 - 3))
    geometry = (inside == [False, True, False]).all(axis=1)
    geometry[0] = False
    contact = (data["gel_force_w"] != 0) | (data["case_force_w"] != 0)
    loaded = contact[:, :, :, 1, :].any(axis=(2, 3))
    free = geometry & ~loaded[:, -1]
    require(np.array_equal(geometry[1:], ["target_released" in g for g in goals])
            and np.array_equal(free[1:], [g.get("target_released", False) for g in goals]),
            "Recog geometry or release disagreement")
    target = xyz[:, 1]
    stable = first_stable(free, target, axes[:, 1])
    require(stable == (n if goals[-1]["success"] else None), "Recog stability disagreement")
    close = np.linalg.norm(target - data["ee"][:, :3] * 1000, axis=1) <= 60
    lifted = close & loaded.any(axis=1) & (target[:, 2] - target[0, 2] >= 15)
    starts = np.flatnonzero(lifted[:-2] & lifted[1:-1] & lifted[2:])
    return int(starts[0]) if starts.size else None


def check_trace(data, n, success, task, start=0):
    """Require a complete command prefix and stop on first success."""
    tac = task == TAC
    flags = data["success"]
    require(flags.dtype == bool and flags.shape == (n + int(not tac),)
            and not flags[:-1].any() and bool(flags[-1]) == success, "terminal flags")
    stride = 4 if tac else 8
    blocks = data["predicted_chunks" if tac else "predicted"]
    actual = data["raw_targets" if tac else "target"]
    require(blocks.shape == ((n+stride-1)//stride, 16, 8) and np.isfinite(blocks).all()
            and np.array_equal(actual, blocks[:, start:start+stride].reshape(-1, 8)[:n]),
            "prediction prefix differs from commands")
    clock = data["sim_step" if tac else "physical"]
    require(clock.shape == (n+1,) and np.all(np.diff(clock) == (1 if tac else 2)),
            "discontinuous native clock")


def tac_result(result, key, checkpoint, scenes):
    mode = "act_tactile" if key.mode == ACT else key.mode
    check(result, key, suite="tac_recog", task_id=7, backend="gsmini", model=mode,
          train_seed=int(key.seed), checkpoint_sha256=checkpoint, status="completed",
          max_steps=552, success_timing="first_satisfied_control_step", score_type="nominal",
          score_complete=True, development_only=True, scene_reset="fresh_per_seed",
          replan_every_steps=4, control_hz=20.0, replan_hz=5.0, seeds=scenes,
          episodes_completed=len(scenes), episodes_requested=len(scenes))
    contract = json.dumps(result["success_contract"], sort_keys=True).encode()
    require(hashlib.sha256(contract).hexdigest() == CONTRACT, "changed task goals")
    episodes = result["episodes"]
    require([e["seed"] for e in episodes] == scenes, "repeated or missing native episode")
    total = sum(e["success"] for e in episodes)
    check(result, key, successes=total, success_rate=total / len(scenes))
    end = episodes[scenes.index(int(key.scene))]
    verdict(end["success"], end["steps"], end["reason"], TAC)
    check(end, key, status="completed", seed=int(key.scene))
    check(end["perturbation"], key, enabled=False, kinds=[], object_scale=1.0)
    return end


def tac_trajectory(root, key, hashes, end, contract):
    trace = read_json(root / "trace.json", hashes.get("trace.json"))
    check(trace, key, scene_seed=int(key.scene), train_seed=int(key.seed),
          mode="act_tactile" if key.mode == ACT else key.mode, steps=end["steps"],
          dt=0.05, decimation=5, physics_dt=0.01, object_names=CAPS,
          destination="bowl", score=contract, goal=end["goal_status"])
    goals = read_json(root / "goals.json", hashes["goals.json"])
    require(len(goals) == end["steps"] and goals[-1] == end["goal_status"]
            and all(g["success"] is False for g in goals[:-1])
            and goals[-1]["success"] is end["success"], "inconsistent native goals")
    digest(root / "reset.json", hashes["reset.json"])
    digest(root / "trajectory.npz", hashes["trajectory.npz"])
    with np.load(root / "trajectory.npz", allow_pickle=False) as data:
        check_trace(data, len(goals), end["success"], TAC)
        return tac_states(data, goals)


def uni_trajectory(root, key, hashes, checkpoint, success, steps, reason):
    result = read_json(root / "result.json", hashes["result.json"])
    mode = {ACT: "act_tactile", DP: "diffusion_tactile"}.get(key.mode, key.mode)
    choice = "rough" if int(key.scene) in (8800, 8801, 8803) else "plain"
    goal = "orange" if choice == "rough" else "green"
    start = int(key.mode == DP)
    check(result, key, policy=mode, task="grasp_classify", train_seed=int(key.seed),
          scene=int(key.scene), checkpoint=checkpoint, choice=choice, goal=goal,
          clock_hz=60, physical_hz=120, contact_initialization="official pre_move",
          force=False, max_steps=300, success=success, steps=steps, reason=reason,
          prefix_start=start, replans=(steps+7)//8)
    for name in ("reset.json", "trajectory.npz", "claimed.json"):
        check(result["files"], key, **{name: hashes[name]})
        digest(root / name, hashes[name])
    with np.load(root / "trajectory.npz", allow_pickle=False) as data:
        check_trace(data, steps, success, UNI, start)
        item, pad = data["item"], data[goal][0]
        require(item.shape == (steps+1, 7) and np.isfinite(item).all()
                and np.isfinite(pad).all(), "invalid UniVTAC states")
        frame = rotations(pad[3:7])
        delta = (item[:, :3].astype(float) - pad[:3]) @ frame - [0, 0, 0.015]
        cosine = rotations(item[:, 3:7])[:, :, 2] @ frame[:, 2]
        reached = (np.abs(delta) < [0.02, 0.02, 0.01]).all(axis=1) & (cosine > 0.965)
        require(np.array_equal(reached, data["success"]), "UniVTAC pose disagreement")
