"""Shared offline calculations for clean51 trajectories and FM boundary evidence."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from fm_boundary_audit import breakdown, first, univtac
from fm_vision_probe import read, THRESHOLD
from report_univtac import local_pose, predicate, rotation, validate
from tacmind_rollout import checksum, require
from uni_eval_protocol import SCENES
from univtac_data import EXEC, TASK
from verify_fm_campaign import inspect_controller, qualify, read_npz, scene_delta

TRAINING = "91fc71b768d07e2d200f6845c9d577ffde75f98371ae177311e71bb351356ed5"
LAGS = (1, 4, 8)


def training_reference(original):
    p = original.parent / "fm_boundary_20261225/training_reference/training.json"
    require(checksum(p) == TRAINING, "training reference changed")
    ref = read(p)[TASK]
    require(ref["windows"] == 515 and ref["training_episodes"] == 16
            and ref["peak_all"] < THRESHOLD and not ref["tm"], "wrong original projection")
    return ref


def geometry(z, goal):
    """The fixed pads use relative coordinates in their own frames, as in check_success."""
    other = "green" if goal == "orange" else "orange"
    d, cos = local_pose(z["item"], z[goal][0])
    w, opposite = local_pose(z["item"], z[other][0])
    a = z[goal][0, :2].astype(float) - z[other][0, :2]
    a /= np.linalg.norm(a)
    item = z["item"][:, :3].astype(float)
    ee = z["ee"][:, :3].astype(float)
    relative = np.einsum("ti,tij->tj", item - ee, rotation(z["ee"][:, 3:]))
    return dict(axis_mm=(item[:, :2] - item[0, :2]) @ a * 1000,
                goal_x_mm=d[:, 0]*1000, goal_y_mm=d[:, 1]*1000, goal_z_mm=d[:, 2]*1000,
                goal_xy_mm=np.linalg.norm(d[:, :2], axis=1)*1000,
                goal_mm=np.linalg.norm(d, axis=1)*1000, goal_cos=cos,
                goal_xy_ok=(abs(d[:, :2]) < .02).all(1), goal_ok=predicate(d, cos),
                other_x_mm=w[:, 0]*1000, other_y_mm=w[:, 1]*1000, other_z_mm=w[:, 2]*1000,
                other_mm=np.linalg.norm(w, axis=1)*1000, other_cos=opposite,
                other_xy_ok=(abs(w[:, :2]) < .02).all(1), other_ok=predicate(w, opposite),
                relative_ee_drift_mm=np.linalg.norm(relative - relative[0], axis=1)*1000)


def motion(z):
    """Command indices are zero based. First post measurement for command t is state t+1."""
    y, u, q = (z[k].astype(float) for k in ("predicted", "target", "q"))
    n = len(u)
    rewrites = np.full(n, np.nan)
    rewrites[EXEC::EXEC] = abs(y[1:, 0, :7] - y[:-1, EXEC, :7]).max(1) * 1000
    jumps = np.r_[np.nan, abs(np.diff(u[:, :7], axis=0)).max(1)*1000]
    errors = abs(q[1:, :7] - u[:, :7]).mean(1)*1000
    alarm = (rewrites > 50) | (jumps > 50) | (errors > 5)
    return dict(rewrite_mrad=rewrites, jump_mrad=jumps, post_mae_mrad=errors, alarm=alarm)


def alarm_times(m):
    ix = np.arange(len(m["alarm"]))
    fault = first(m["alarm"])
    later = first((ix > EXEC) & m["alarm"])
    stable = (m["jump_mrad"] <= 50) & (m["post_mae_mrad"] <= 5)
    recovery = None
    if fault is not None:
        recovery = next((j for j in range(fault+1, len(ix)-EXEC+1)
                         if stable[j:j+EXEC].all()), None)
    return dict(first_alarm_t=fault, later_alarm_t=later,
                later_jump_gt50_t=first((ix > EXEC) & (m["jump_mrad"] > 50)),
                later_mae_gt5_t=first((ix > EXEC) & (m["post_mae_mrad"] > 5)),
                recovery_after_alarm_t=recovery,
                next_alarm_t=None if recovery is None else first((ix >= recovery+EXEC) & m["alarm"]))


def check_controller(c, z):
    names = [f"panda_joint{i+1}" for i in range(7)] + ["panda_finger_joint1", "panda_finger_joint2"]
    np.testing.assert_array_equal(c["joint_names"], names)
    np.testing.assert_array_equal(c["physics"], z["physical"])
    sent = z["target"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]]
    for k in ("receiver", "sim_buffer", "adopted", "velocity_target", "velocity", "stiffness", "damping", "press_mm"):
        shape = (len(sent) + 1, 2 if k == "press_mm" else 9)
        require(c[k].shape == shape and np.isfinite(c[k]).all(), "invalid controller readout " + k)
    for k, limits in (("stiffness", [1250000]*7+[2000]*2), ("damping", [2500]*7+[100]*2)):
        np.testing.assert_array_equal(c[k], np.broadcast_to(limits, c[k].shape))
    for k in ("receiver", "sim_buffer", "adopted"):
        np.testing.assert_array_equal(c[k][1:], sent)


def initial_comparison(original, z, row, other):
    key = f'{row["scene"]}_{row["policy"]}'
    folder = original / "output" / other / key
    r = read(folder / "result.json")
    require(r == read(folder.parent / "complete.json")["results"][key]
            and r["files"]["trajectory.npz"] == checksum(folder / "trajectory.npz")
            and r["scene"] == row["scene"] and r["policy"] == row["policy"], "changed reference")
    ref = read_npz(folder / "trajectory.npz")
    return dict(scene=row["scene"], reference=other, current=row["group"], same_goal=int(row["goal"] == r["goal"]),
                same_choice=int(row["choice"] == r["choice"]), **scene_delta(ref, z))


def edit_counts(rows):
    result = dict(n_edited_requests=sum(r["edits"] > 0 for r in rows),
                  first_edit_t=next((r["t"] for r in rows if r["edits"]), None))
    for lag in LAGS:
        events = [r["t"] for r in rows if r[f"edit_lag{lag}"]]
        result.update({f"n_edited_lag{lag}": len(events), f"first_edit_lag{lag}_t": min(events, default=None)})
    return result


def summarize_episode(sim, plan, done, scene, mode, group, ref, schema):
    """Independently reproduce outcome, clock, signed axes, and the preregistered strict flags.

    The old per-channel / steps z columns are a projection onto the full original training
    vector. The request ledger is authoritative for *actual* selected and edited conditions.
    """
    key = f"{scene}_{mode}"
    require(scene in SCENES and plan["weights"][mode] and plan["prefix_start"][mode] == 0, "wrong episode")
    info, dist = validate(sim, plan, done, mode, scene)
    folder = sim / key
    trace = univtac(folder, group, plan["weights"][mode])
    z = read_npz(trace.path)
    require(z["q"].dtype == z["target"].dtype == z["predicted"].dtype == np.float32,
            "unexpected control precision")
    out = defaultdict(list)
    extra = {}
    c = None
    if "controller" in done:
        p = folder / "controller.npz"
        receipt = done["controller"][key]
        require(receipt == read(folder / "controller.json") and receipt["file"] == checksum(p)
                and receipt["result"] == info["result_sha256"]
                and receipt["arm_rad"] == receipt["finger_m"] == 0, "controller receipt mismatch")
        c = read_npz(p)
        check_controller(c, z)
        trace.processed = c["adopted"][1:]
        extra, out["controller"] = inspect_controller(scene, z, c, info["goal"])
        extra["first_lost_bilateral_state"] = first(c["press_mm"].min(1) <= 0)
    breakdown(trace, ref, out)
    row = out["episodes"][0]
    g, m = geometry(z, info["goal"]), motion(z)
    np.testing.assert_array_equal(g["goal_ok"], z["success"])
    np.testing.assert_array_equal(dist*1000, g["goal_mm"])
    clocks = alarm_times(m)
    q = z["q"].astype(float)
    tmin = int(g["goal_mm"].argmin())
    tmax = row.get("max_rewrite_t")
    times = z["worker_ms"]
    flags = qualify(row) if len(z["target"]) >= 16 else dict(
        strict_second=None, any_alarm=int(m["alarm"].any()), tracking_full=int(row["all_mae_mrad"] <= 1.1),
        strict_all=None)
    require(flags["any_alarm"] == int(m["alarm"].any()), "alert reconstruction mismatch")
    row.update(**extra, **flags, **clocks, schema=schema, condition_role="original_32d_projection",
               recurrence=int(flags["strict_second"] == 1 and clocks["later_alarm_t"] is not None),
               elapsed_s=done["results"][key]["elapsed_s"], latency_p50_ms=np.median(times),
               latency_p95_ms=np.percentile(times, 95), latency_max_ms=times.max(),
               first_other_pose_state=first(g["other_ok"]), first_other_xy_state=first(g["other_xy_ok"]),
               first_goal_xy_state=first(g["goal_xy_ok"]), nearest_goal_state=tmin,
               nearest_goal_x_mm=g["goal_x_mm"][tmin], nearest_goal_y_mm=g["goal_y_mm"][tmin],
               nearest_goal_z_mm=g["goal_z_mm"][tmin], nearest_goal_cos=g["goal_cos"][tmin],
               first_block_axis_mm=g["axis_mm"][EXEC] if len(q) > EXEC else None,
               first_two_blocks_axis_mm=g["axis_mm"][16] if len(q) > 16 else None,
               max_relative_ee_drift_mm=g["relative_ee_drift_mm"].max(),
               final_relative_ee_drift_mm=g["relative_ee_drift_mm"][-1],
               max_axis_mm=g["axis_mm"].max(), min_axis_mm=g["axis_mm"].min(),
               first_finger_mae_um=abs(q[1:, 7]-z["target"][:, 7]).mean()*1e6,
               second_finger_mae_um=abs(q[1:, 8]-z["target"][:, 7]).mean()*1e6,
               peak_jump_mrad=np.nanmax(m["jump_mrad"]), peak_jump_t=int(np.nanargmax(m["jump_mrad"])))
    if tmax is not None:
        require(row["max_rewrite_mrad"] == m["rewrite_mrad"][tmax], "wrong rewrite time")
    resets = {f"{name}_{j}": v for name in ("q", "item", "ee", "orange", "green") for j, v in enumerate(z[name][0])}
    out["reset"].append(dict(scene=scene, choice=row["choice"], goal=row["goal"],
                             physical_reset=int(z["physical"][0]), **resets))
    for t in range(len(q)):
        r = dict(scene=scene, state=t, seconds=t/60, **{k: v[t] for k, v in g.items()})
        if c is not None:
            r.update(press_l_mm=c["press_mm"][t, 0], press_r_mm=c["press_mm"][t, 1])
        if t < len(q)-1:
            r.update({k: v[t] if np.isfinite(v[t]) else None for k, v in m.items()})
        out["geometry"].append(r)
    for r in out["per_channel"]:
        r["role"] = "original_32d_projection"
    return out, z, info, dist
