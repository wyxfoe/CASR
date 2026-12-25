"""C3. Keep terminal-only original receipts separate from kinematic diagnostics."""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

from ovtm_audit_io import PLUG, VIS, at, check, first, identity, load, read, sha, spans, tacmind_arrays
from ovtm_audit_signals import norm, rotation, signals, tcp


def final_score(task, goal):
    """Only values actually recorded by the original scorer. No onset times."""
    if task == PLUG[0]:
        m = re.search(r"xyz=(\[.*?\]), tilt=([\d.]+)rad.*hand gap=([\d.]+)m", goal["reason"])
        check(m, goal)
        delta = np.array(json.loads(m[1]))*1000
        radial, axial, angle = norm(delta[:2]), delta[2], float(m[2])
        return dict(final_radial_mm=radial, final_axial_mm=axial, final_angle_deg=np.degrees(angle),
                    final_hand_mm=float(m[3])*1000, miss_radial=radial >= 2, miss_axial=abs(axial) >= 12,
                    miss_angle=None if angle == .17 else angle > .17)
    radial, axial = goal["radial_error_m"]*1000, goal["axial_error_m"]*1000
    angle = goal["orientation_error_rad"]
    return dict(final_radial_mm=radial, final_axial_mm=axial, final_angle_deg=np.degrees(angle),
                miss_radial=radial > 3, miss_axial=not -1 <= axial <= 4,
                miss_angle=goal["axis_alignment"] < .98 or np.cos(angle) < .98)


def stability(geo, xyz, attitude, dynamic):
    """Dynamic needs three valid samples. Precision resets its drift anchor on a miss."""
    passed = np.zeros(len(geo), bool)
    for start, stop in spans(geo):
        if dynamic:
            passed[start+2:stop] = True
            continue
        anchor = start
        for i in range(start+1, stop):
            if (norm(xyz[i]-xyz[anchor]) > 2 or
                    (attitude[anchor].inv()*attitude[i]).magnitude() > .02):
                anchor = i
            passed[i] = i-anchor >= 10
    return passed


def geometry(z, tr, goals):
    dyn = tr["task"] == PLUG[1]
    sc = tr["score"]
    goal = sc["goal"]
    plug, socket = z["objects"][:, 0, :7], z["destination"][:, :7]
    plug_rot, fixture = rotation(plug[:, 3:]), rotation(socket[:, 3:])
    offset = goal["goal_offset_in_fixture_m" if dyn else "target_local_offset"]
    quat = goal["expected_object_local_quat_wxyz" if dyn else "expected_object_local_quat"]
    desired = (socket[:, :3]+fixture.apply(offset))*1000
    desired_rot = fixture*rotation(quat)
    p = plug[:, :3].astype(float)*1000
    delta = p-desired
    if dyn:
        v = goal["bore_axis_local"]
        axis = fixture.apply(v/norm(v))
        check((sc["stable_steps"], goal["success_axial_range_m"], goal["success_radial_tolerance_m"],
               goal["success_axis_alignment"], goal["require_full_orientation"]) ==
              (3, [-.001, .004], .003, .98, True), tr["task"])
    else:
        # For this power socket the native scorer uses world Z, not the tilted plug axis.
        axis = np.broadcast_to([0., 0., 1.], delta.shape)
        np.testing.assert_allclose(fixture.apply([0, 0, 1]), axis, atol=1e-5)
        check((sc["pose_window_s"], sc["max_position_drift_m"], sc["max_orientation_drift_rad"],
               goal["xy_threshold"], goal["height_threshold"], sc["max_tilt_rad"], sc["min_hand_gap_m"],
               sc["check_velocity"]) == (.5, .002, .02, .002, .012, .17, .06, False), tr["task"])
    axial = np.sum(delta*axis, axis=1)
    radial = norm(delta-axial[:, None]*axis)
    phi = (desired_rot.inv()*plug_rot).magnitude()
    alignment = (desired_rot.apply([0, 0, 1])*plug_rot.apply([0, 0, 1])).sum(1)
    hand = norm(p-z["ee"][:, :3].astype(float)*1000)
    for key, array in (("goal_delta_m", delta/1000), ("axial_m", axial/1000), ("radial_m", radial/1000),
                       ("orientation_rad", phi), ("axis_alignment", alignment)):
        np.testing.assert_allclose(z[key], array, atol=2e-6, rtol=1e-6, err_msg=key)
    if dyn:
        geo = (radial <= 3) & (axial >= -1) & (axial <= 4) & (alignment >= .98) & (np.cos(phi) >= .98)
        for key, a in (("radial_error_m", radial/1000), ("axial_error_m", axial/1000),
                       ("orientation_error_rad", phi), ("axis_alignment", alignment)):
            # Position residuals include float32 loss of precision far outside the work area.
            np.testing.assert_allclose(a[1:], [g[key] for g in goals], atol=1e-5, rtol=1e-6)
    else:
        geo = (radial < 2) & (abs(axial) < 12) & (phi < .17) & (hand > 60)
        np.testing.assert_array_equal(geo[1:], ["xy_error_m" in g for g in goals])
        observed = []
        for i, g in enumerate(goals, 1):
            if "xy_error_m" in g:
                observed.append([g["xy_error_m"]*1000, g["axial_error_m"]*1000, phi[i]])
            else:
                f = final_score(tr["task"], g)
                observed.append([f["final_radial_mm"], abs(f["final_axial_mm"]), np.radians(f["final_angle_deg"])])
        np.testing.assert_allclose(np.c_[radial, abs(axial), phi][1:], observed, atol=.00051, rtol=1e-6)
    geo[0] = False
    passed = stability(geo, p, plug_rot, dyn)
    np.testing.assert_array_equal(passed[1:], z["success"])
    return dict(plug=p, desired=desired, delta=delta, axial=axial, radial=radial,
                angle=np.degrees(phi), axis_angle=np.degrees(np.arccos(np.clip(alignment, -1, 1))),
                hand=hand, geo=geo, passed=passed, distance=norm(delta))


def mesh_gap(root, r, z):
    folder = root/VIS/"mesh_separation"/r["task"].replace("/", "_")/f"seed_{r['scene']}"/r["policy"]
    m = read(folder/"mesh.json")
    check((m["task"], m["policy"], m["seed"], m["trajectory"]) ==
          (r["task"], r["policy"], r["scene"], r["trajectory_sha256"]), folder)
    sha(folder/"mesh.npz", m["sha256"])
    a = load(folder/"mesh.npz")
    np.testing.assert_allclose(a["time"], z["time"], atol=1e-6)
    gap = a["gap_mm"]
    check(np.all(gap >= 0) and gap.min() == m["min_gap_mm"], folder)
    return gap, m["sha256"]


def prolong(x):
    return np.concatenate((x, np.full_like(x[:1], np.nan, dtype=float)))


def velocity(x):
    """Backward difference at state k in mm/s. No future sample at k=0."""
    return np.r_[np.nan, np.diff(x)*20]


def trace(root, r, z, tr, goals, refs, channels):
    geo = geometry(z, tr, goals)
    mesh, digest = mesh_gap(root, r, z)
    check(not tr["pair_report"]["actor_headers"], identity(r))
    fk = tcp(z)
    ee = z["ee"][:, :3].astype(float)*1000
    tool = rotation(z["ee"][:, 3:7])
    local = tool.inv().apply(geo["plug"]-ee)
    orientation = tool.inv()*rotation(z["plug_pose"][:, 3:7])
    # Express all 3-D terms at the same site using only the initial grasp transform.
    measured = ee+tool.apply(local[0])
    raw = fk["raw"]+fk["raw_rot"].apply(local[0])
    sent = fk["sent"]+fk["sent_rot"].apply(local[0])
    shift = geo["plug"]-measured
    np.testing.assert_allclose(norm(shift), norm(local-local[0]), atol=1e-8)
    difference = sent-raw
    tracking = measured[1:]-sent
    force = np.maximum(z["gel_peak_N"], z["case_peak_N"])[:, :, 0]
    held = force > 0
    stats, channels_t = signals(r, z, refs[r["task"]], channels)
    fine = np.maximum(norm(z["gel_force_w"][1:]), norm(z["case_force_w"][1:]))[..., 0].reshape(-1, 2) > 0
    np.testing.assert_array_equal(fine.reshape(-1, 5, 2).any(1), held[1:])
    gaps = spans(~fine.any(1))
    stable = spans(~fine.any(1), 15)
    stats.update(mesh_sha256=digest, fk_um=fk["fk_um"], fk_urad=fk["fk_urad"],
                 fine_bilateral_n=fine.all(1).sum(), fine_samples=len(fine), fine_loss_runs=len(gaps),
                 fine_empty_s=(gaps[0][0]+1)/100 if gaps else None,
                 fine_sustained_empty_s=(stable[0][0]+1)/100 if stable else None)
    state = dict(time=z["time"], gap=mesh, ee=ee, raw_tcp=prolong(fk["raw"]), sent_tcp=prolong(fk["sent"]),
                 held=held.sum(1), l_peak=force[:, 0], r_peak=force[:, 1], local_mm=norm(shift),
                 local_deg=np.degrees((orientation[0].inv()*orientation).magnitude()),
                 rigid=measured, raw=prolong(raw), sent=prolong(sent), shift=shift,
                 process=prolong(difference), tracking=prolong(tracking), track_mm=prolong(norm(tracking)),
                 raw_grip=prolong(z["raw_targets"][:, -1]), sent_grip=prolong(z["applied_targets"][:, -1]),
                 opening=z["actual_opening_m"]*1000, cmd_opening=prolong(z["finger_processed"].sum(1)*1000),
                 **{k: prolong(x) for k, x in channels_t.items()}, **geo)
    for key in ("desired", "ee", "plug", "raw", "sent"):
        state[key+"_vy"] = velocity(state[key][:, 1])
    state["speed"] = np.r_[np.nan, norm(np.diff(geo["plug"], axis=0))*20]
    state["axial_v"], state["radial_v"] = velocity(geo["axial"]), velocity(geo["radial"])
    return stats, state


def compare(d, ref):
    """Subtract expert at the same time. u[k] acts between sample k and k+1."""
    n = min(len(d["time"]), len(ref["time"]))-1
    def diff(name):
        return d[name][:n+1]-ref[name][:n+1]
    terms = {name: diff(name) for name in ("raw", "process", "tracking", "shift", "plug")}
    np.testing.assert_allclose(sum(terms[k][:-1] for k in ("raw", "process", "tracking"))+terms["shift"][1:],
                               terms["plug"][1:], atol=1e-8)
    info = {}
    for name in ("raw_tcp", "sent_tcp", "ee", "raw", "sent", "rigid", "plug", "desired"):
        x = norm(diff(name))
        if name in ("raw_tcp", "sent_tcp", "raw", "sent"):
            x = x[:-1]
        for limit in (5, 10):
            info[f"{name}_diff{limit}_t"] = first(x >= limit, 5)
        d[name+"_diff"] = np.pad(x, (0, len(d["time"])-len(x)), constant_values=np.nan)
    for name, vec in terms.items():
        if name in ("raw", "process", "tracking"):
            vec = np.vstack([np.full(3, np.nan), vec[:-1]])
        d["contrib_"+name] = np.pad(vec, ((0, len(d["time"])-len(vec)), (0, 0)), constant_values=np.nan)
    return info


def descending(d, depth):
    """First inbound axial crossing. Linear interpolation of continuous quantities only."""
    z = d["axial"]
    i = first((z[:-1] > depth) & (z[1:] <= depth))
    if i is None:
        return None
    w = (z[i]-depth)/(z[i]-z[i+1])
    def interp(k):
        return (1-w)*d[k][i]+w*d[k][i+1]
    e = interp("delta")
    return dict(depth_mm=depth, prior_t=i, fraction=w, time_s=(i+w)/20, radial_mm=norm(e[:2]),
                dx_mm=e[0], dy_mm=e[1], angle_deg=interp("angle"), local_mm=interp("local_mm"),
                axial_v_mm_s=(z[i+1]-z[i])*20, gap_mm=interp("gap"))


def approach_y(d, separation):
    """Compare motion at the first crossing of a signed plug-to-moving-goal Y offset."""
    delta = d["delta"]
    y = delta[:, 1]
    i = first((y[:-1] < separation) & (y[1:] >= separation))
    if i is None:
        return None
    w = (separation-y[i])/(y[i+1]-y[i])
    e = (1-w)*delta[i]+w*delta[i+1]
    return dict(prior_t=i, fraction=w, time_s=(i+w)/20, dx_mm=e[0], dy_mm=e[1], dz_mm=e[2],
                relative_vy_mm_s=(y[i+1]-y[i])*20, goal_vy_mm_s=d["desired_vy"][i+1],
                ee_vy_mm_s=d["ee_vy"][i+1], local_mm=(1-w)*d["local_mm"][i]+w*d["local_mm"][i+1])


def events(r, d, comparison):
    near = first(d["gap"] <= .2)
    lost = first(d["held"] == 0, 3)
    loss_one = first(d["held"] < 2, 3)
    opening = first(d["opening"] > d["opening"][0]+5, 3)
    n = len(d["time"])
    k = np.arange(n)
    unsupported = first((d["held"] == 0) & (d["local_mm"] >= 10) &
                        (k < (opening if opening is not None else n)), 3)
    closest = int(d["distance"].argmin())
    i = near if near is not None else closest
    info = dict(**comparison, same_expert=r["scene"] == 9000,
                min_gap_mm=d["gap"].min(), min_gap_t=int(d["gap"].argmin()),
                near_t=near, zero_gap_t=first(d["gap"] <= 1e-6), geometry_t=first(d["geo"]),
                stable_t=first(d["passed"]), closest_t=closest, closest_mm=d["distance"][closest],
                radial_min_mm=d["radial"].min(), first_no_load_t=lost, first_one_off_t=loss_one,
                loss_runs=len(spans(d["held"] == 0, 3)), final_loaded_sides=d["held"][-1],
                reloaded_t=first((k > lost) & (d["held"] > 0), 3) if lost is not None else None,
                unsupported_t=unsupported, open5_t=opening, local3_t=first(d["local_mm"] >= 3, 3),
                local10_t=first(d["local_mm"] >= 10, 3), turn5_t=first(d["local_deg"] >= 5, 3),
                local_max_mm=d["local_mm"].max(), turn_max_deg=d["local_deg"].max(),
                local_max_to_near_or_closest_mm=d["local_mm"][:i+1].max())
    if r["task"] == PLUG[1]:
        info.update(first_ee_over_goal_y_t=first(d["ee"][:, 1] >= d["desired"][:, 1]),
                    first_plug_over_goal_y_t=first(d["delta"][:, 1] >= 0))
    for label, t in (("near", near), ("closest", closest), ("final", n-1)):
        if t is None:
            continue
        for name, unit in (("radial", "mm"), ("axial", "mm"), ("angle", "deg"), ("local_mm", ""),
                           ("axis_angle", "deg"), ("hand", "mm")):
            info[f"{label}_{name}"+("_"+unit if unit else "")] = d[name][t]
    dyn = r["task"] == PLUG[1]
    info.update(miss_radial=d["radial"][-1] > 3 if dyn else d["radial"][-1] >= 2,
                miss_axial=not -1 <= d["axial"][-1] <= 4 if dyn else abs(d["axial"][-1]) >= 12,
                miss_angle=np.cos(np.radians(d["angle"][-1])) < .98 if dyn else np.radians(d["angle"][-1]) >= .17)
    if r["success"]:
        event, t, stage = "official_success", info["stable_t"], "success"
    else:
        if lost is not None and (near is None or lost < near):
            stage = "D" if unsupported is not None and unsupported <= lost+6 else "C"
        elif near is None:
            stage = "H" if d["distance"][0]-d["distance"].min() < 10 else ("B" if d["distance"].min() > 60 else "E")
        elif d["radial"][near] > (3 if dyn else 2):
            stage = "E"
        else:
            stage = "G" if d["distance"].min() < 15 else "F"
        if comparison.get("plug_diff10_t") is not None:
            event, t = "plug_expert_gap_10mm", comparison["plug_diff10_t"]
        elif lost is not None and (near is None or lost < near):
            event, t = "pre_approach_load_interruption", lost
        elif near is not None:
            event, t = "mesh_near_outside_goal", near
        else:
            event, t = "closest_without_mesh_approach", closest
    if r["group"] == "nominal":
        check(stage == r["previous_stage"], (identity(r), stage, r["previous_stage"]))
    info.update(event=event, event_s=at(t), stage=stage)
    return info


def analyze(root, ledger, refs, channels):
    records, traces, depths, starts = [], {}, [], {}
    full = [r for r in ledger if r["task"] in PLUG and r["coverage"] == "trajectory"]
    groups = Counter((r["task"], r["scene"]) for r in full)
    for r in ledger:
        if r["task"] not in PLUG or r["coverage"] == "trajectory":
            continue
        goals = read(root/r["source"])["episodes"][r["scene"]-9000]["goal_status"]
        check(not goals["success"] and r["previous_stage"] == "unresolved_legacy", identity(r))
        records.append(dict(**r, **final_score(r["task"], goals), event="unknown_terminal_only",
                            event_s=None, stage="unresolved_legacy"))
    for r in sorted(full, key=lambda row: row["policy"] != "expert"):
        t, s, p = r["task"], r["scene"], r["policy"]
        z, tr, goals = tacmind_arrays(root, r, verify=False)
        init = [tr[k] for k in ("initial", "reset", "contract", "score", "filters", "initial_fixture_velocity_y")]
        check(init == starts.setdefault((t, s), init), identity(r))
        stats, d = trace(root, r, z, tr, goals, refs, channels)
        traces[t, p, s] = d
        comparison = compare(d, traces[t, "expert", s]) if s == 9000 and p != "expert" else {}
        info = events(r, d, comparison)
        records.append(dict(**r, **info, **stats, same_reset=groups[t, s] > 1))
        if t == PLUG[0]:
            for level in (90, 80, 70, 65, 60, 55, 50, 45, 40, 35, 33.65, 30, 25, 20, 15, 12, 10, 8, 5):
                point = descending(d, level)
                if point:
                    depths.append({**identity(r), "align": "first_descending_z", **point})
        else:
            for level in (-130, -80, -50, -30, -15, -10, 0):
                point = approach_y(d, level)
                if point:
                    depths.append({**identity(r), "align": "first_increasing_dy", **point})
    return records, traces, depths
