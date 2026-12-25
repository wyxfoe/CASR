"""Trajectory-only S3 comparisons. State s follows command s-1, with no extrapolated tail."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from campaign_shared import SCENES
from fm_boundary_audit import first
from s3_campaign_contract import LABELS, MODES, PAD
from tacmind_rollout import require
from uni_eval_gates import relative_rotation, spans
from uni_eval_metrics import geometry, motion
from verify_fm_campaign import scene_delta


def first_pad(g, goal, *, xy=False):
    """Both axes, height and orientation must agree at one state for a full hit."""
    suffix = "xy_ok" if xy else "ok"
    correct, wrong = g["goal_" + suffix], g["other_" + suffix]
    require(not (correct & wrong).any(), "ambiguous pad assignment")
    when = first(correct | wrong)
    if when is None:
        return "none", None
    other = "green" if goal == "orange" else "orange"
    return (goal if correct[when] else other), when


def first_change(values):
    """Index of the first nonzero sign opposite to the first nonzero sign."""
    nz = np.flatnonzero(values)
    return first(values * values[nz[0]] < 0) if len(nz) else None


def direction(axis):
    """Separate instantaneous reversal, origin crossing and change after the first prefix."""
    delta = np.diff(axis, prepend=axis[0])
    at = np.arange(len(axis))
    a = axis[8] if len(axis) > 8 else None
    b = axis[16] if len(axis) > 16 else None
    return dict(axis8=a, axis16=b, delta1=a, delta2=None if b is None else b-a,
                axis9=axis[9] if len(axis) > 9 else None, final_axis_mm=axis[-1],
                first_increment_reversal=first_change(delta), first_origin_crossing=first_change(axis),
                first_opposite_after8=None if not a else first((at > 8) & (axis*a < 0)),
                first_toward_correct=first(axis > 0), first_toward_wrong=first(axis < 0),
                first_positive_after_negative=first((axis > 0) & np.maximum.accumulate(axis < 0)))


def contact(press, drift, hit):
    """Indentation and relative displacement are observations, not a force or grasp label."""
    row = dict(first_loss_bilateral=None, first_both_zero=None, bilateral_fraction=None,
               bilateral_until_hit=None, both_zero_states=None, last_bilateral=None,
               max_drift_mm=float(drift.max()), final_drift_mm=float(drift[-1]),
               max_drift_to_hit_mm=None if hit is None else float(drift[:hit+1].max()),
               grasp_status="unknown")
    if press is None or not np.isfinite(press).all():
        return row
    require(press.shape == (len(drift), 2), "wrong two-finger evidence")
    both = (press > 0).all(axis=1)
    zero = (press == 0).all(axis=1)
    row.update(first_loss_bilateral=first(~both), first_both_zero=first(zero),
               bilateral_fraction=float(both.mean()), both_zero_states=spans(zero),
               bilateral_until_hit=None if hit is None else int(both[:hit+1].all()),
               last_bilateral=int(np.flatnonzero(both)[-1]) if both.any() else None,
               grasp_status="bilateral_indent_all" if both.all() else
                            "both_zero_observed" if zero.any() else "bilateral_interrupted")
    return row


def latency(requests):
    row = dict(requests=len(requests))
    for key, name in (("compute_ms", "compute"), ("worker_ms", "rtt")):
        values = np.asarray([r[key] for r in requests], dtype=float)
        require(len(values) and np.isfinite(values).all() and (values > 0).all(), "invalid latency")
        row[name + "_p50_ms"], row[name + "_p95_ms"] = np.percentile(values, [50, 95])
        row[name + "_over_window"] = int(np.sum(values > 1000*8/60))
        slowest = int(np.argmax(values))
        row[name + "_max_ms"] = values[slowest]
        row[name + "_max_scene"] = requests[slowest]["scene"]
        row[name + "_max_t"] = requests[slowest]["t"]
    return row


def _peak(x):
    if not np.isfinite(x).any():
        return None, None
    i = int(np.nanargmax(x))
    return float(x[i]), i


def tracking(z, r, m):
    e, jumps, rewrites = (m[k] for k in ("post_mae_mrad", "jump_mrad", "rewrite_mrad"))
    n = len(e)
    rewrite8, jump8 = (float(x[8]) if n > 8 else None for x in (rewrites, jumps))
    b2 = float(e[8:16].mean()) if n >= 16 else None
    early = int(rewrite8 <= 20 and jump8 <= 25 and b2 <= 1) if b2 is not None else None
    strict = int(early and e.mean() <= 1.1 and not m["alarm"].any()) if early is not None else None
    require(early == r["strict_second"] and strict == r["strict_all"], "continuity disagreement")
    max_rw, rw_t = _peak(rewrites)
    max_jump, jump_t = _peak(jumps)
    max_bjump, bjump_t = _peak(np.where(np.isfinite(rewrites), jumps, np.nan))
    max_mae, mae_t = _peak(e)
    if n >= 16:
        np.testing.assert_allclose([rewrite8, jump8, b2, e.mean(), max_rw, max_jump, max_mae],
                                   [r[k] for k in ("second_rewrite_mrad", "second_cmd_jump_mrad",
                                    "second_block_mae_mrad", "all_mae_mrad", "max_rewrite_mrad",
                                    "peak_jump_mrad", "peak_post_step_mae_mrad")], rtol=1e-12, atol=1e-12)
    y, u = z["predicted"].astype(float), z["target"].astype(float)
    return dict(strict_second=early, strict_all=strict, joint=None if strict is None else int(r["success"] and strict),
                rewrite8=rewrite8, jump8=jump8, block2_mae=b2, first16_mae=e[:16].mean() if n >= 16 else None,
                first8_mae=e[:8].mean() if n >= 8 else None, all_mae=e.mean(), first_alarm_t=first(m["alarm"]),
                max_rewrite=max_rw, max_rewrite_t=rw_t, max_jump=max_jump, max_jump_t=jump_t,
                max_step_mae=max_mae, max_step_mae_t=mae_t, max_boundary_jump=max_bjump, max_boundary_jump_t=bjump_t,
                rewrite_axis=None if rw_t is None else 1+int(abs(y[rw_t//8, 0, :7]-y[rw_t//8-1, 8, :7]).argmax()),
                jump_axis=None if jump_t is None else 1+int(abs(u[jump_t, :7]-u[jump_t-1, :7]).argmax()),
                recovery_after_alarm_t=r["recovery_after_alarm_t"], next_alarm_t=r["next_alarm_t"])


def episode(r, z, press, requests):
    """Compute all geometry, deltas and command chronology from this episode's own reset."""
    goal, mode, scene = r["goal"], r["mode"], r["scene"]
    require(mode in MODES and r["choice"] == LABELS[scene] and goal == PAD[r["choice"]], "wrong label")
    g, m = geometry(z, goal), motion(z)
    axis = g["axis_mm"]
    n = len(z["target"])
    require(len(axis) == n+1 == r["steps"]+1 and
            [x["t"] for x in requests] == list(range(0, n, 8)) and
            all(x["scene"] == scene and x["mode"] == mode for x in requests), "bad time or request order")
    np.testing.assert_array_equal(z["success"], g["goal_ok"])
    np.testing.assert_array_equal(z["worker_ms"], [x["worker_ms"] for x in requests])
    full, hit = first_pad(g, goal)
    xy, xy_t = first_pad(g, goal, xy=True)
    win, wrong = first(g["goal_ok"]), first(g["other_ok"])
    require((win == n if r["success"] else win is None) and wrong == r["first_other_pose_state"],
            "native outcome or wrong-pad time disagreement")
    pos = first(g["goal_xy_ok"])
    other = "green" if goal == "orange" else "orange"
    v = z[goal][0, :2].astype(float) - z[other][0, :2]
    v /= np.linalg.norm(v)
    ee = z["ee"][:, :2].astype(float)
    hand = (ee-ee[0]) @ v * 1000
    tilt = relative_rotation(z["ee"], z["item"])
    meta = {k: r[k] for k in ("mode", "scene", "choice", "goal", "run_id", "job_id", "attempt", "historical",
                               "schema", "variant", "train_seed", "success", "reason", "steps", "stage",
                               "trace_sha256", "result_sha256")}
    u, y = z["target"].astype(float), z["predicted"].astype(float)
    q0 = z["q"][0].astype(float)
    row = dict(**meta, weights_sha256=r["checkpoint_sha256"], first_pad=full, first_pad_state=hit,
               first_correct=int(full == goal), first_goal=win, first_other=wrong,
               wrong_then_success=int(full == other and win is not None), first_xy_pad=xy, first_xy_state=xy_t,
               first_goal_xy=pos, first_other_xy=first(g["other_xy_ok"]), success_s=None if win is None else win/60,
               goal_xy_states=spans(g["goal_xy_ok"]), other_pose_states=spans(g["other_ok"]),
               goal_pose_states=spans(g["goal_ok"]), min_goal_mm=g["goal_mm"].min(), final_goal_mm=g["goal_mm"][-1],
               first_goal_xy_z_mm=None if pos is None else g["goal_z_mm"][pos],
               min_abs_z_in_goal_xy_mm=None if pos is None else abs(g["goal_z_mm"][g["goal_xy_ok"]]).min(),
               max_relative_angle_deg=tilt.max(),
               online_plan_j7_8_mrad=1000*(y[0, 7, 6]-q0[6]), online_plan_j7_16_mrad=1000*(y[0, 15, 6]-q0[6]),
               sent_j7_16_mrad=None if n < 16 else 1000*(u[15, 6]-q0[6]),
               j7_rewrite8_mrad=None if n <= 8 else 1000*(y[1, 0, 6]-y[0, 8, 6]),
               **tracking(z, r, m), **direction(axis), **contact(press, g["relative_ee_drift_mm"], hit),
               **latency(requests))
    curve = []
    for s in range(n+1):
        point = dict(mode=mode, scene=scene, state=s, seconds=s/60, command_t=s-1 if s else None,
                     delta_mm=axis[s]-axis[s-1] if s else None, ee_axis_mm=hand[s], relative_angle_deg=tilt[s],
                     item_z_mm=1000*float(z["item"][s, 2]), **{k: a[s] for k, a in g.items()})
        for k, values in m.items():
            point[k] = values[s-1] if s and np.isfinite(values[s-1]) else None
        for j, side in enumerate(("left", "right")):
            point[f"{side}_press_mm"] = (None if press is None or not np.isfinite(press[s, j]) else press[s, j])
        curve.append(point)
    return row, curve


def chronology(r, curve):
    """Join command events to post states, preserving the two distinct indices."""
    labels = {}
    def mark(state, name):
        if state is not None:
            labels.setdefault(state, []).append(name)
    for s in (0, 8, 9, 16):
        if s < len(curve):
            mark(s, "state_" + str(s))
    for name in ("first_increment_reversal", "first_origin_crossing", "first_opposite_after8",
                 "first_goal_xy", "first_other_xy", "first_pad_state", "first_other", "first_goal",
                 "first_loss_bilateral", "first_both_zero"):
        mark(r[name], name)
    for name in ("first_alarm_t", "max_rewrite_t", "max_jump_t", "max_step_mae_t"):
        if r[name] is not None:
            mark(r[name]+1, "post_" + name)
    mark(r["steps"], "terminal")
    return [dict(events=" ".join(labels[s]), **curve[s]) for s in sorted(labels)]


def group(rows):
    """One row per scheduled class member, including non-hits. No denominator shortcuts."""
    mode = rows[0]["mode"]
    require([r["scene"] for r in rows] == list(SCENES) and all(
        r["mode"] == mode and r["choice"] == LABELS[r["scene"]] and r["goal"] == PAD[r["choice"]]
        and r["first_pad"] in ("orange", "green", "none") and r["first_correct"] == int(r["first_pad"] == r["goal"])
        and r["success"] in (0, 1) for r in rows), "missing, duplicated or inconsistent episode")
    by_class = []
    for label, n in (("rough", 3), ("plain", 2)):
        targets = [r for r in rows if r["choice"] == label]
        require(len(targets) == n, "wrong label denominator")
        counts = {k: sum(r["first_pad"] == k for r in targets) for k in ("orange", "green", "none")}
        ok = sum(r["success"] for r in targets)
        gates = {key: sum(r[key] for r in targets) if all(r[key] is not None for r in targets) else None
                 for key in ("strict_second", "strict_all", "joint", "wrong_then_success")}
        by_class.append(dict(mode=mode, choice=label, goal=PAD[label], n=n, **counts, **gates,
                             first_correct=counts[PAD[label]], first_rate=counts[PAD[label]]/n,
                             success=ok, success_rate=ok/n))
    summary = dict(mode=mode, n=len(rows), historical=int(mode == "vision"),
                   balanced_first=sum(r["first_rate"] for r in by_class)/2,
                   balanced_success=sum(r["success_rate"] for r in by_class)/2)
    for row in by_class:
        for key in ("success", "success_rate", "first_correct", "first_rate", "orange", "green", "none"):
            summary[row["choice"] + "_" + key] = row[key]
    for key in ("success", "first_correct", "strict_second", "strict_all", "joint", "wrong_then_success"):
        value = None if any(r[key] is None for r in rows) else sum(r[key] for r in rows)
        summary[key] = value
        summary[key + "_rate"] = None if value is None else value / len(rows)
    for key in ("orange", "green", "none"):
        summary[key] = sum(r[key] for r in by_class)
    for key in ("first16_mae", "all_mae", "rewrite8", "jump8", "block2_mae"):
        values = [r[key] for r in rows]
        summary[key + "_median"] = None if None in values else np.median(values)
        summary[key + "_worst"] = None if None in values else max(values)
    return summary, by_class


def pairs(episodes, raw):
    indexed = {(r["mode"], r["scene"]): r for r in episodes}
    require(len(indexed) == len(episodes) == 15 and
            set(indexed) == set(raw) == {(m, s) for m in MODES for s in SCENES}, "wrong comparison keys")
    rows = []
    for s in SCENES:
        for a, b in combinations(MODES, 2):
            left, right = indexed[a, s], indexed[b, s]
            z1, z2 = raw[a, s], raw[b, s]
            common = min(left["steps"], right["steps"])
            delta = scene_delta(z1, z2)
            q = z2["q"][0].astype(float)-z1["q"][0].astype(float)
            r = dict(scene=s, choice=LABELS[s], reference=a, comparison=b, common_steps=common,
                     first_pad_a=left["first_pad"], first_pad_b=right["first_pad"],
                     arm_norm_mrad=1000*np.linalg.norm(q[:7]), left_finger_um=q[7]*1e6,
                     right_finger_um=q[8]*1e6, **delta)
            for side, z in (("a", z1), ("b", z2)):
                r["common_mae_" + side] = motion(z)["post_mae_mrad"][:common].mean()
            for k in ("success", "first_correct", "joint", "strict_second", "strict_all",
                      "axis8", "axis16", "first16_mae", "all_mae"):
                r["delta_" + k] = None if left[k] is None or right[k] is None else right[k] - left[k]
            rows.append(r)
    return rows
