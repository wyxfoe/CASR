"""Read-only independent Recog 07 checks using only measured arrays and terminal flags.

The official result is the recorded verdict. Physical reconstructions must agree,
never substitute for a missing verdict. Units here are seconds, radians and mm.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .records import require


CAPS = ["cap_smooth", "cap_horizontal", "cap_crosshatch"]
MODALITIES = ("agentview", "wristview", "gsmini_left", "gsmini_right")


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def first(values):
    indices = np.flatnonzero(values)
    return int(indices[0]) if indices.size else None


def target_loaded(z):
    """Target-specific load from either sensor case or gel at each of five physics ticks."""
    force = np.logical_or(z["gel_force_w"][:, :, :, 1, :], z["case_force_w"][:, :, :, 1, :])
    return force.any(axis=(2, 3))


def lift_index(z):
    """First of three consecutive loaded post-states. The target is cap_horizontal."""
    xyz = np.asarray(z["objects"][:, 1, :3], dtype=np.float64) * 1000
    tcp = z["ee"][:, :3] * 1000
    good = (xyz[:, 2] - xyz[0, 2] >= 15) & (np.linalg.norm(xyz - tcp, axis=1) <= 60)
    good &= target_loaded(z).any(axis=1)
    good[0] = False
    return first(np.lib.stride_tricks.sliding_window_view(good, 3).all(axis=-1)) if len(good) >= 3 else None


def placement_times(z, goals):
    """Independent geometric, release and drift-window check on all three objects.

    The archived nominal bowl is level. Use its top and floor offsets and the
    oriented support function of a 43 x 43 x 24 mm cap, as in the frozen scorer.
    Quaternions use wxyz. Sign-invariant angular drift follows from the inner product.
    """
    bowl = z["destination"].astype(float)
    require(np.max(abs(bowl[:, 4:7])) <= 1e-6, "unexpected bowl tilt")
    caps = z["objects"].astype(float)
    q = caps[:, :, 3:7].copy()
    length = np.linalg.norm(q, axis=-1, keepdims=True)
    require(np.max(abs(length - 1)) < 1e-4, "invalid cap orientations")
    q /= length
    w, x, y, v = np.moveaxis(q, -1, 0)
    axis = np.stack([2*(x*v + y*w), 2*(y*v - x*w), 1 - 2*(x*x + y*y)], axis=-1)
    support = (21.5 * (np.abs(2*(x*v - y*w)) + np.abs(2*(y*v + x*w)))
               + 12 * np.abs(axis[..., 2]))
    centers = 1000 * (caps[..., :3] - bowl[:, None, :3]) + 12 * axis
    inside = ((np.linalg.norm(centers[:, :, :2], axis=2) <= 18)
              & (centers[..., 2] <= 28.16645)
              & (centers[..., 2] - support >= .00195 - 3))
    correct = inside[:, 1] & ~inside[:, 0] & ~inside[:, 2]
    correct[0] = False
    released = correct & ~target_loaded(z)[:, -1]
    require(np.array_equal(correct[1:], ["target_released" in g for g in goals]), "geometry trace")
    require(np.array_equal(released[1:], [g.get("target_released", False) for g in goals]), "release trace")
    stable = anchor = None
    for i, free in enumerate(released):
        if not free:
            anchor = None
        elif (anchor is None or np.linalg.norm(caps[anchor, 1, :3] - caps[i, 1, :3]) > .005
              or abs(float(q[anchor, 1] @ q[i, 1])) < np.cos(.1/2)):
            anchor = i
        elif i - anchor >= 10:
            stable = i
            break
    return {"geometry_i": first(correct), "released_i": first(released), "stable_i": stable}


def controls(z):
    command = z["arm_processed"].astype(np.float64)
    measured = z["joints"][:, :7].astype(np.float64)
    delta = np.diff(command, axis=0, prepend=measured[:1]) * 1000
    exceeded = ((abs(delta) > [37, 70, 38, 62, 16, 25, 52]).any(axis=1)
                | (np.linalg.norm(delta, axis=1) > 94))
    return dict(continuous=int(not exceeded.any()), first_jump_t=first(exceeded),
                discontinuities=int(exceeded.sum()),
                arm_mae_mrad=float(np.abs(measured[1:] - command).mean() * 1000))


def review_physics(z, plans, goals, trace, end):
    n = end["steps"]
    require(1 <= n <= 552 and len(goals) == n, "length")
    shapes = {"ee": (n+1, 7), "objects": (n+1, 3, 13), "destination": (n+1, 13),
              "gel_force_w": (n+1, 5, 2, 3, 3), "case_force_w": (n+1, 5, 2, 3, 3),
              "joints": (n+1, 9), "arm_processed": (n, 7), "raw_targets": (n, 8),
              "applied_targets": (n, 8), "success": (n,), "predicted_chunks": ((n+3)//4, 16, 8)}
    for name, shape in shapes.items():
        require(z[name].shape == shape and np.isfinite(z[name]).all(), f"bad {name}")
    require(z["success"].dtype == bool and np.array_equal(z["success"], [g["success"] for g in goals])
            and not z["success"][:-1].any() and goals[-1] == end["goal_status"]
            and bool(z["success"][-1]) is end["success"], "native verdict flags")
    require(np.array_equal(z["time"], np.arange(n+1)*.05)
            and np.array_equal(z["sim_step"], np.arange(n+1)+trace["first_counter"]), "clock")
    require(np.array_equal(plans["t"], np.arange(0, n, 4))
            and np.array_equal(plans["target"], z["predicted_chunks"])
            and np.array_equal(plans["target"][:, :4].reshape(-1, 8)[:n], z["raw_targets"]), "prefix")
    lower, upper = np.array(trace["arm_limits"] + [[-1, 1]], np.float32).T
    require(np.array_equal(z["raw_targets"].clip(lower, upper), z["applied_targets"])
            and np.allclose(z["arm_processed"], z["applied_targets"][:, :7], rtol=0, atol=3e-6),
            "controller targets")
    lift = lift_index(z)
    times = placement_times(z, goals)
    require(times["stable_i"] == (n if end["success"] else None), "stability vs official verdict")
    return dict(target_lift_i=lift, correct_lift=int(lift is not None), **times, **controls(z))


def initial_poses(trace, z):
    """Recompute archived pose hashes together with the numeric values for error bounds."""
    poses = {}
    for phase in ("reset", "initial"):
        for label in ("joints", "objects", "destination"):
            a = np.array(trace[phase][label], dtype="<f8")
            require(a.shape == z[label][0].shape and np.isfinite(a).all(), "pose layout")
            if phase == "initial":
                require(np.array_equal(a, z[label][0]), f"first observed {label}")
            if label != "joints":
                a = a[..., :7].reshape(-1, 7).copy()
                for quat in a[:, 3:]:
                    require(abs(np.linalg.norm(quat) - 1) < 1e-5, "non-unit orientation")
                    if quat[np.argmax(abs(quat))] < 0:
                        quat *= -1
            a[a == 0] = 0
            poses[f"{phase}_{label}"] = a
    return poses
