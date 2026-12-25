"""C2. Reconstruct individual contact, lift, transport and in-container events."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from ovtm_audit_io import CAP, TM, at, check, first, identity, spans, tacmind_arrays
from ovtm_audit_signals import norm, panda, pose_window, rotation, signals, tcp

TARGET = "cap_horizontal"


def contacts(mask):
    """Historical 5-tick dwell and <10 tick grouping. Return zero-based half-open spans."""
    merged = []
    for i, j in spans(mask, 5):
        if merged and i-merged[-1][1] < 10:
            merged[-1] = (merged[-1][0], j)
        else:
            merged.append((i, j))
    return merged


@lru_cache(maxsize=4)
def cap_solids(folder, cap):
    """Read the unscaled, upright cylinder and box primitives of the four sealed assets."""
    path = folder/("blind_"+cap)/("blind_"+cap+".usd")
    text = path.read_text()
    check("metersPerUnit = 1" in text and 'upAxis = "Z"' in text and "xformOp:rotate" not in text
          and "xformOp:orient" not in text, path)
    solids = []
    for part in text.split("double3 xformOp:translate = (")[1:]:
        center = np.fromstring(part.split(")")[0], sep=",")*1000
        if 'def Cylinder "Geometry"' in part:
            check('axis = "Z"' in part, path)
            radius = float(part.split("double radius = ")[1].split()[0])*1000
            half = float(part.split("double height = ")[1].split()[0])*500
            solids.append((center, (radius, half)))
        else:
            check('def Cube "Geometry"' in part and "double size = 1" in part, path)
            extents = part.split("float3 xformOp:scale = (")[1].split(")")[0]
            solids.append((center, np.fromstring(extents, sep=",")*500))
    check(len(solids) == {"cap_horizontal": 4, "cap_smooth": 1, "cap_vertical": 9,
                          "cap_crosshatch": 12}[cap] == text.count("PhysicsCollisionAPI"), path)
    # Every cap has the same nominal local bounds despite different ridges.
    limits = [(p, np.array([h[0], h[0], h[1]]) if len(h) == 2 else h) for p, h in solids]
    np.testing.assert_allclose(np.min([p-h for p, h in limits], axis=0), [-21.5, -21.5, 0], atol=1e-6)
    np.testing.assert_allclose(np.max([p+h for p, h in limits], axis=0), [21.5, 21.5, 24], atol=1e-6)
    return solids


def bottom_rise(axes, root_rise, solids):
    """Exact support of the authored shapes along world Z relative to their own reset plane."""
    heights = []
    for center, size in solids:
        if len(size) == 2:
            depth = norm(axes[:, :2])*size[0]+abs(axes[:, 2])*size[1]
        else:
            depth = abs(axes) @ size
        heights.append(axes @ center-depth)
    bottom = root_rise+np.min(heights, axis=0)
    return bottom-bottom[0]


def cap_geometry(z, target):
    # Nominal blind_cap_horizontal.usd has a 24 mm tall body with three 21.5 mm radius rings.
    # The native scorer rotates the asset bounds (including empty corners), not a cylinder.
    obj = z["objects"][:, target]
    rot = rotation(obj[:, 3:7])
    center = (obj[:, :3]-z["destination"][:, :3])*1000 + rot.apply([0, 0, 12])
    vertical = rot.as_matrix()[:, 2, :]
    bottom = center[:, 2]-abs(vertical) @ [21.5, 21.5, 12]
    angle = np.degrees(np.arccos(np.clip(vertical[:, 2], -1, 1)))
    return norm(center[:, :2]), center[:, 2], bottom, angle


@lru_cache(maxsize=1)
def cup_limits(assets):
    """Read the active mesh extent. The older cylinder and wall colliders are disabled."""
    path = assets/"glazed_rim_porcelain_ramekin"/"asset.usda"
    text = path.read_text()
    mesh = text.split('def Mesh "BlindRamekinVisual"')[1].split('over "glazed_rim_porcelain_ramekin"')[0]
    check("physics:collisionEnabled = 1" in mesh and text.count("active = false") == 26, path)
    corners = re.search(r"extent = \[\((.*?)\), \((.*?)\)\]", mesh)
    check(corners, path)
    return tuple(float(v.split(",")[-1])*650 for v in corners.groups())


def score_trace(z, tr, goals, k, combined, assets):
    xy, cz, bottom, angle = cap_geometry(z, k)
    xy_log = []
    for m in goals:
        if "distance_error_m" in m:
            xy_log.append(m["distance_error_m"]*1000)
        else:
            match = re.search(r"goal in failed for cap_horizontal: distance=([.0-9]+)m", m["reason"])
            check(match, m)
            xy_log.append(float(match[1])*1000)
    np.testing.assert_allclose(xy[1:], xy_log, rtol=0, atol=.051)  # failure strings round to .0001 m
    # Native geometry uses the rotated asset bounds, unlike bottom_rise's individual solids.
    sc = tr["score"]
    check((sc["floor_tolerance_m"], sc["pose_window_s"], sc["max_position_drift_m"],
           sc["max_orientation_drift_rad"], sc["stable_steps"]) == (.003, .5, .005, .1, 1), sc)
    floor, top = cup_limits(assets)
    np.testing.assert_allclose(z["destination"][:, 4:7], 0., atol=1e-6)
    geo = np.ones(len(xy), bool)
    for spec in sc["goals"]:
        j = tr["object_names"].index(spec["ref_obj"])
        check(spec["xy_threshold"] == .018 and spec["relationship"] == ("in" if j == k else "not_in"), spec)
        dist, z0, bound, _ = cap_geometry(z, j)
        inside = (dist <= 18) & (z0 <= top) & (bound >= floor-3)
        geo &= inside if j == k else ~inside
    np.testing.assert_array_equal(geo[1:], ["target_released" in m for m in goals])
    free = ~combined.reshape(len(goals), 5, 2, -1)[:, -1, :, k].any(1)
    released = geo & np.r_[False, free]
    np.testing.assert_array_equal(released[1:], [m.get("target_released", False) for m in goals])
    obj = z["objects"][:, k]
    passed = pose_window(released, obj[:, :3].astype(float)*1000, rotation(obj[:, 3:7]), 5, .1)
    np.testing.assert_array_equal(passed[1:], z["success"])
    check(not (passed & ~released).any(), tr["mode"])
    if passed.any():
        m = goals[-1]
        check(m["stable_duration_s"] >= .5 and m["peak_position_drift_m"] <= .005 and
              m["peak_orientation_drift_rad"] <= .1, m)
    rim = np.r_[np.nan, [m.get("center_below_rim_m", np.nan)*1000 for m in goals]]+cz
    np.testing.assert_allclose(rim[np.isfinite(rim)], top, atol=.001)
    return dict(xy=xy, center_z=cz, bottom=bottom, angle=angle, geo=geo, released=released,
                vertical_margin=np.minimum(top-cz, bottom-floor+3),
                passed=passed, free=np.r_[False, free], rim=rim)


def pull(fk, opening, contact, threshold=15, closed=40):
    """Scan from every loaded observed boundary. Separate withdrawal from closed lift.

    At a start state i with a load, compare the next 10 commands with measured TCP z[i].
    At least 3 consecutive commands must exceed the threshold before the opening target
    exceeds closed. Report actual rise separately, without treating following as a grasp.
    """
    n = len(opening)
    starts = np.flatnonzero(contact[:-1])
    ix = starts[:, None]+np.arange(10)
    safe = np.minimum(ix, n-1)
    zz = fk["actual"][:, 2]
    held = np.logical_and.accumulate(opening[safe] <= closed, axis=1)
    loaded = np.logical_and.accumulate(contact[1:][safe], axis=1)
    candidates = {}
    for name, x, mask in (("raw", fk["raw"][:, 2], held), ("sent", fk["sent"][:, 2], held),
                          ("actual", zz[1:], held), ("withdraw", zz[1:], True),
                          ("loaded_sent", fk["sent"][:, 2], held & loaded),
                          ("loaded_actual", zz[1:], held & loaded)):
        valid = (ix < n) & (x[safe]-zz[starts, None] >= threshold) & mask
        ok = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
        times = ix[:, :-2][ok]
        post = name in ("actual", "withdraw", "loaded_actual")
        candidates[name] = int(times.min())+post if len(times) else None
    return candidates


def planned_lift(z, fk, contact):
    """Check 16-slot forecasts on loaded requests, even if the tail was never issued."""
    blocks = z["predicted_chunks"]
    if blocks.shape[1] != 16:
        return None, None
    times = np.flatnonzero(contact[:-1:4])*4
    if not len(times):
        return 0, None
    p, r = panda(z["joints"][:1], z["robot_base"][:1])
    offset = r[0].inv().apply(z["ee"][0, :3]-p[0])
    block = blocks[times//4]
    q = block[..., :7].reshape(-1, 7)
    p, r = panda(q, np.repeat(z["robot_base"][times], 16, axis=0))
    rise = (p+r.apply(offset))[:, 2].reshape(-1, 16)*1000-fk["actual"][times, 2:3]
    closed = np.logical_and.accumulate(block[..., 7] <= 0, axis=1)
    good = (rise >= 15) & closed
    eligible = (good[:, 2:] & good[:, 1:-1] & good[:, :-2]).any(1)
    return int(eligible.sum()), (times[eligible][0]/20 if eligible.any() else None)



def inspect_cap(z, fk, gel, combined, j, name, opening, solids):
    n = len(opening)
    xyz = z["objects"][:, j, :3].astype(float)*1000
    rise = xyz[:, 2]-xyz[0, 2]
    ee = fk["actual"]
    gap = norm(xyz-ee)
    touch = gel[:, :, j]
    loads = combined[:, :, j]
    contact = np.r_[False, loads.reshape(n, 5, 2).any((1, 2))]
    raw_approach = first(norm(xyz[:-1]-fk["raw"]) <= 60, 3)
    sent_approach = first(norm(xyz[:-1]-fk["sent"]) <= 60, 3)
    actual_approach = first(gap <= 60, 3)
    held = (rise >= 15) & (gap <= 60) & contact
    lift = first(held, 3)
    gel_both = spans(touch.all(1), 5)
    both = spans(loads.all(1), 5)
    times = contacts(touch.any(1))
    pulls = pull(fk, opening, contact)
    peak = int(rise.argmax())
    axes = rotation(z["objects"][:, j, 3:7]).as_matrix()[:, 2, :]
    angle = np.degrees(np.arccos(np.clip(axes[:, 2], -1, 1)))
    bottom = bottom_rise(axes, rise, solids)
    # From a loaded boundary, does the TCP later leave with the gripper open?
    pos = np.flatnonzero(contact[:-1])
    ix = np.minimum(n-1, pos[:, None]+np.arange(40))
    withdrawal = (ee[ix+1, 2]-ee[pos, None, 2] >= 15) & (opening[ix] > 40)
    opened_at = ix[withdrawal]
    def onset(ranges):
        return (ranges[0][0]+1)/100 if ranges else None
    def maximum(ranges):
        return max((b-a for a, b in ranges), default=0)/100
    info = dict(cap=name, raw_approach_s=at(raw_approach), sent_approach_s=at(sent_approach),
                actual_approach_s=at(actual_approach), contact_s=onset(times), contact_n=len(times),
                bilateral_gel_s=onset(gel_both), bilateral_gel_max_s=maximum(gel_both),
                bilateral_any_s=onset(both), bilateral_any_max_s=maximum(both),
                peak_rise_mm=rise.max(), tilt_at_peak_deg=angle[peak],
                peak_bottom_rise_mm=bottom.max(), bottom_rise_at_root_peak_mm=bottom[peak],
                bottom_5mm_s=at(first(bottom >= 5, 3)), bottom_15mm_s=at(first(bottom >= 15, 3)),
                bottom_at_lift_mm=bottom[lift] if lift is not None else None,
                loaded_peak_s=at(peak) if contact[peak] else None,
                rise_15mm_ticks=(rise >= 15).sum(), final_rise_mm=rise[-1],
                min_rise_after_peak_mm=rise[peak:].min(),
                open_withdraw_s=at(int(opened_at.min())+1) if len(opened_at) else None,
                pull_10_s=at(pull(fk, opening, contact, 10)["sent"]),
                pull_20_s=at(pull(fk, opening, contact, 20)["sent"]),
                pull_50gap_s=at(pull(fk, opening, contact, closed=50)["sent"]), first_5mm_s=at(first(rise >= 5, 3)),
                first_15mm_s=at(first(rise >= 15, 3)), lift_s=at(lift),
                max_rise_loaded_mm=rise[contact].max() if contact.any() else None,
                min_ee_gap_mm=gap.min(),
                **{"pull_"+key+"_s": at(i) for key, i in pulls.items()})
    if lift is not None:
        lose = first((np.arange(n+1) > lift) & ~contact, 3)
        info["lost_after_lift_s"] = at(lose)
        info["peak_after_lift_mm"] = rise[lift:].max()
        info["post_lift_fall_s"] = at(first((np.arange(n+1) > lift) & (rise < 5), 3))
    events = []
    for a, b in times:
        # Only joint/pose samples exist at 20 Hz. Never assign exact contact coordinates.
        i, end = (a+5)//5, (b+4)//5
        w = slice(i, end+1)
        after = slice(i, min(n, end+12)+1)
        events.append(dict(cap=name, start_s=(a+1)/100, last_s=b/100, boundary_s=i/20,
                           tcp_xy_offset_mm=norm(ee[i, :2]-xyz[i, :2]), tcp_z_offset_mm=ee[i, 2]-xyz[i, 2],
                           left_and_right_gel_s=maximum(spans(touch[a:b].all(1))),
                           left_and_right_any_s=maximum(spans(loads[a:b].all(1))),
                           min_cmd_mm=opening[i-1:end].min(), min_opening_mm=z["actual_opening_m"][w].min()*1000,
                           max_contact_rise_mm=rise[w].max(), peak_next_rise_mm=rise[after].max(),
                           end_plus_600ms_tcp_rise_mm=ee[after, 2].max()-ee[w, 2].min()))
    return info, events, contact, rise


def episode(r, z, tr, goals, cap_table, event_table, assets):
    names = tr["object_names"]
    target = tr["scene_keys"].index("object")
    check(names[target] == tr["score"]["goals"][0]["ref_obj"] == TARGET and
          [s.rsplit("/", 1)[1] for s in tr["filters"]] == names, identity(r))
    task = tr["contract"]["task_definition"]
    check(task["objects"][TARGET]["scale"] == [1, 1, 1] and
          task["objects"][TARGET]["type"] == "blind_cap_horizontal" and
          task["objects"][tr["destination"]]["type"] == "glazed_rim_porcelain_ramekin" and
          np.allclose(task["objects"][tr["destination"]]["scale"], .65), tr["mode"])
    fk = tcp(z)
    opening = z["finger_processed"].sum(1)*1000
    def positive(name):
        f = np.linalg.norm(z[name+"_force_w"][1:], axis=-1)
        return f.reshape(-1, 2, len(names)) > 0
    gel = positive("gel")
    combined = gel | positive("case")
    sc = score_trace(z, tr, goals, target, combined, assets)
    observations, events = [], []
    loaded = combined.any((1, 2)).reshape(len(opening), 5).any(1)
    predicted_n, predicted_s = planned_lift(z, fk, np.r_[False, loaded])
    trace = dict(time=z["time"], tcp_z=fk["actual"][:, 2], command_z=np.r_[fk["sent"][:, 2], np.nan],
                 opening=z["actual_opening_m"]*1000, command_opening=np.r_[opening, np.nan], **sc)
    for j, name in enumerate(names):
        asset = task["objects"][name]
        check(asset["scale"] == [1, 1, 1] and asset["type"] == "blind_"+name, name)
        obj, ev, load, rise = inspect_cap(z, fk, gel, combined, j, name, opening, cap_solids(assets, name))
        observations.append(obj)
        events.extend(ev)
        trace[name] = rise
        if j == target:
            trace["target_loaded"] = load
            trace["target_gel"] = gel[:, :, j].sum(1)
            trace["target_both"] = combined[:, :, j].all(1)
    cap_table.extend({**identity(r), **x} for x in observations)
    events.sort(key=lambda e: (e["start_s"], e["last_s"], e["cap"]))
    event_table.extend({**identity(r), **x} for x in events)
    touches = [(e["start_s"], e["cap"]) for e in events]
    lifts = sorted((o["lift_s"], o["cap"]) for o in observations if o["lift_s"] is not None)
    def earliest(pairs):
        if not pairs:
            return None, None
        return pairs[0][0], ("simultaneous" if len(pairs) > 1 and pairs[1][0] == pairs[0][0] else pairs[0][1])
    start, touched = earliest(touches)
    lift, selected = earliest(lifts)
    obj = observations[target]
    target_lift = obj["lift_s"]
    correct = selected == TARGET
    wrong = selected not in (None, "simultaneous", TARGET)
    native = at(first(sc["passed"]))
    goal = at(first(sc["geo"]))
    released = at(first(sc["released"]))
    n = len(opening)
    k = np.arange(n+1)
    xy = sc["xy"]
    on = first(xy <= 18)
    tilt = sc["angle"]
    best = int(xy.argmin())
    transported = first((xy[0]-xy >= 50) & trace["target_loaded"], 3)
    last_touch = events[-1]["last_s"] if events else None
    first_closure = first(opening <= 40, 3)
    peak_obj = max(observations, key=lambda o: o["peak_rise_mm"])
    actual_gap = z["actual_opening_m"]*1e3
    info = dict(fk_um=fk["fk_um"], fk_urad=fk["fk_urad"],
                predicted_pull_n=predicted_n, first_plan_pull_s=predicted_s,
                min_command_mm=opening.min(), min_actual_mm=actual_gap.min(),
                peak_cap=peak_obj["cap"], tilt_at_peak_deg=peak_obj["tilt_at_peak_deg"],
                peak_drop_mm=peak_obj["peak_rise_mm"]-peak_obj["min_rise_after_peak_mm"],
                first_touch_s=start, first_touched=touched, contact_n=len(touches),
                distinct=len(set(name for _, name in touches)), last_touch_s=last_touch,
                remaining_after_touch_s=n/20-last_touch if last_touch is not None else None,
                sequence=" ".join(name[4:] for _, name in touches),
                target_touch_s=obj["contact_s"], target_bilateral_s=obj["bilateral_gel_s"],
                target_bilateral_max_s=obj["bilateral_gel_max_s"], target_lift_s=target_lift,
                first_lift_s=lift, first_lifted=selected, first_correct=correct, first_wrong=wrong,
                remaining_after_lift_s=n/20-lift if lift is not None else None,
                max_rise_mm=max(o["peak_rise_mm"] for o in observations),
                max_bottom_rise_mm=max(o["peak_bottom_rise_mm"] for o in observations),
                target_max_bottom_rise_mm=obj["peak_bottom_rise_mm"],
                max_loaded_rise_mm=max((o["max_rise_loaded_mm"] for o in observations
                                        if o["max_rise_loaded_mm"] is not None), default=None),
                max_target_rise_mm=obj["peak_rise_mm"], target_50mm_progress_s=at(transported),
                target_xy_18_s=at(on), target_xy_min_mm=xy[best], target_xy_min_s=at(best),
                target_xy_final_mm=xy[-1], final_center_z_mm=sc["center_z"][-1],
                best_xy_center_z_mm=sc["center_z"][best], best_xy_bottom_mm=sc["bottom"][best],
                best_xy_vertical_margin_mm=sc["vertical_margin"][best],
                best_xy_tilt_deg=sc["angle"][best],
                final_bottom_mm=sc["bottom"][-1], final_tilt_deg=tilt[-1],
                goal_geometry_s=goal, goal_release_s=released, stable_s=native,
                free_at_end=sc["free"][-1], first_closure_s=at(first_closure))
    for name in ("bilateral_gel_s", "bilateral_any_s", "pull_raw_s", "pull_sent_s", "pull_actual_s",
                 "pull_loaded_sent_s", "pull_loaded_actual_s", "pull_withdraw_s", "first_5mm_s", "first_15mm_s",
                 "pull_10_s", "pull_20_s", "pull_50gap_s", "open_withdraw_s", "bottom_5mm_s", "bottom_15mm_s"):
        info[name] = min((o[name] for o in observations if o[name] is not None), default=None)
    for kind in ("raw", "sent", "actual"):
        key = kind+"_approach_s"
        when, name = earliest(sorted((o[key], o["cap"]) for o in observations if o[key] is not None))
        info[key], info[kind+"_approach_cap"] = when, name
    if target_lift is not None:
        i = round(target_lift*20)
        post = k >= i
        loss = first(post & ~trace["target_loaded"], 3)
        opened = first(post[:-1] & (opening > 40), 3)
        info.update(target_loss_s=at(loss), open_after_lift_s=at(opened),
                    xy_at_loss_mm=xy[loss] if loss is not None else None,
                    xy_at_open_mm=xy[opened] if opened is not None else None,
                    tip_30_s=at(first(post & (tilt >= 30), 3)),
                    lifted_to_geometry_s=goal-target_lift if goal is not None else None,
                    lifted_to_stable_s=native-target_lift if native is not None else None)
    if r["success"]:
        stage, time, event = "success", native, "official_success"
    elif wrong:
        stage, time, event = "wrong_cap_lifted", lift, "wrong_lift"
    elif target_lift is None:
        stage = "contact_no_lift" if touches else "no_sustained_gel_contact"
        if selected == "simultaneous":
            stage = "ambiguous_multiple_caps"
        # This is an observed opportunity, not a timestamp for an irreversible failure.
        if not touches:
            time, event = at(first_closure), "first_close_without_sustained_gel"
            if first_closure is None:
                time, event = n/20, "no_sustained_closure_by_timeout"
        elif info["bilateral_gel_s"] is None:
            time, event = start, "first_touch_no_bilateral_gel"
        else:
            time, event = info["bilateral_gel_s"], "first_bilateral_no_lift"
    elif released is not None:
        stage, time, event = "goal_reached_not_stable", released, "release_without_stability"
    else:
        stage = "target_lifted_no_verified_placement"
        if info["target_loss_s"] is not None:
            time, event = info["target_loss_s"], "load_lost_without_geometry"
        else:
            time, event = target_lift, "lift_without_geometry"
    check(stage == r["previous_stage"], (identity(r), stage, r["previous_stage"]))
    info.update(stage=stage, event_s=time, event=event)
    return info, trace


def analyze(root, ledger, refs, channels):
    asset = root/TM/"TacMind/assets/objects/blind_cap_horizontal/blind_cap_horizontal.usd"
    usd = asset.read_text()
    check("double height = 0.024" in usd and usd.count("double radius = 0.0215") == 3, asset)
    records, traces, resets, objects, events = [], {}, {}, [], []
    for r in ledger:
        if r["task"] not in CAP:
            continue
        z, tr, goals = tacmind_arrays(root, r, verify=False)
        init = [tr[k] for k in ("reset", "initial", "contract", "score", "filters")]
        key = r["task"], r["scene"]
        check(init == resets.setdefault(key, init), key)
        info, data = episode(r, z, tr, goals, objects, events, asset.parent.parent)
        stats, _ = signals(r, z, refs[r["task"]], channels)
        records.append({**r, **info, **stats, "same_reset": True})
        traces[r["task"], r["policy"], r["scene"]] = data
    return records, traces, objects, events
