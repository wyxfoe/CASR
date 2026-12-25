"""Build force, tactile image and action records before looking at per-frame visibility."""
from __future__ import annotations

import json
import numpy as np

from timeline_recog_clock import aligned_t
from timeline_recog_collect import contacts, spans
from timeline_recog_geometry import contact_slot
from timeline_recog_inputs import CAPS, check

SIDES = ("left", "right")


def first(mask, minimum=1, offset=0):
    runs = spans(mask, minimum)
    return runs[0][0]+offset if runs else None


def min_known(*values):
    return min((x for x in values if x is not None), default=None)


def req(t, n):
    if t is None:
        return None
    value = ((int(t)+3)//4)*4
    return value if value < n else None


def at(t):
    return t/20 if t is not None else None


def tick_s(t):
    return t/100 if t is not None else None


def tactile_series(z):
    if "touch" not in z:
        return None
    pad = z["touch"].astype(np.int16)
    rest = np.median(pad[:12], axis=0)
    diff = np.abs(pad-rest)
    mae = diff.mean(axis=(2, 3))
    count = (diff >= 5).sum(axis=(2, 3))
    on = (mae >= 1) & (count >= 24)
    valid = not (on[:12].any() or np.any(z["gel"][:12]) or np.any(z["case"][:12]))
    runs = [spans(on[:, side], 2) for side in range(2)]
    return dict(valid=valid, on=on, mae=mae, count=count, runs=runs, changed=diff.max((2, 3)) > 0)


def match_image(event, forces, series, n):
    """Require a rising image run and matching same-pad load by confirmation."""
    missing = dict(touch_frame=None, touch_confirm_frame=None, first_read_t=None, t=None,
                   touch_side=None, matching_sides=None, image_first_t=None,
                   first_change_frame=None, first_change_request=None, tactile_reliable=-1)
    if series is None:
        return dict(missing, image_status="no_tactile_archive")
    if not series["valid"]:
        return dict(missing, image_status="unstable_or_loaded_reference")
    a, b = event["first_touch_tick"], event["last_tick"]
    start, stop = max(0, (a+4)//5-1), min(n, (b+4)//5+2)
    # Force tick k maps to the first control boundary at ceil(k/5).
    current = np.zeros((n, 2), bool)
    j = CAPS.index(event["cap"])
    for side in range(2):
        ticks = np.flatnonzero(forces[a-1:b, side, j])+a
        frames = (ticks+4)//5
        current[frames[frames < n], side] = True
    raw = first(series["changed"][start:stop].any(1), offset=start)
    missing.update(first_change_frame=raw, first_change_request=req(raw, n))
    aligned = []
    for side in range(2):
        for u, v in series["runs"][side]:
            if start <= u < stop and current[max(0, u-1):u+2, side].any():
                aligned.append((u, side, v))
    if not aligned:
        return dict(missing, tactile_reliable=0, image_status="no_new_matched_pair")
    u, side, end = min(aligned)
    t = req(max(u+1, (event["confirm_tick"]+4)//5), n)
    if t is not None and u < t-31:
        t = None
    missing.update(touch_frame=u, touch_confirm_frame=u+1, touch_side=SIDES[side],
                   image_first_t=req(u, n), first_read_t=t, t=t, tactile_reliable=1,
                   matching_sides="|".join(sorted({SIDES[s] for _, s, _ in aligned})),
                   image_status="matched" if t is not None else "no_later_complete_request")
    return missing


def rise_trace(target_z, z0, start, stop):
    """Backtrack sustained height crossings to the beginning of that departure."""
    above = target_z[start:stop]-z0
    pos = first(above >= 15, 3)
    if pos is None:
        return None, None
    lo = max(0, pos-10)
    motion = first(above[lo:pos+1] > 1, offset=lo)
    return start+pos, start+motion


def commitment(z, fk, event, stop, limit):
    """Use teacher resolution or earliest action onset, not the later observed outcome."""
    n = len(z["raw"])
    frame = (event["first_touch_tick"]+4)//5
    start = max(0, frame-1)
    end = min(n, stop)
    early = z["raw"][:end, 7] <= 0
    open_at = None
    for u, v in spans(~early, 3):
        if u >= start and u > 0 and early[u-1]:
            open_at = u
            break
    if "post_contact_match" in z and frame < end:
        comparison = z["post_contact_match"][frame:end]
        resolved = first(comparison >= 0, offset=frame)
        teacher = int(z["post_contact_match"][resolved]) if resolved is not None else None
    else:
        resolved = teacher = None
    z0 = fk["actual"][frame, 2]
    lift, motion = rise_trace(fk["raw"][:, 2], z0, start, end)
    sent, sent_motion = rise_trace(fk["sent"][:, 2], z0, start, end)
    observed, _ = rise_trace(fk["actual"][:, 2], z0, frame, min(len(fk["actual"]), end+1))
    commit = min_known(open_at, motion, resolved)
    last = None if commit is None else min(commit//4, (limit-1)//4)*4
    cause = []
    if commit is not None:
        if commit == open_at:
            cause.append("open")
        if commit == motion:
            cause.append("lift" if early[motion] else "withdraw")
        if commit == resolved:
            cause.append("teacher_match")
    return dict(commit_frame=commit, commit_source_t=None if commit is None else commit//4*4,
                commit_reason="|".join(cause) or "censored_no_commitment",
                last_adjustable_t=last, strict_previous_t=last-4 if last is not None and last >= 4 else None,
                teacher_resolution_frame=resolved, teacher_match=teacher, open_frame=open_at,
                raw_departure_frame=motion, sent_departure_frame=sent_motion,
                raw_rise15_frame=lift, sent_rise15_frame=sent, observed_rise15_frame=observed,
                departure_type=(("lift" if early[lift] else "withdraw") if lift is not None else ""),
                command_request_t=motion//4*4 if motion is not None else None,
                opening_request_t=open_at//4*4 if open_at is not None else None)


def relevant(slot, cap, explored):
    if slot is None:
        return [], "unknown_slot"
    if cap == "cap_horizontal":
        return [f"position_s{slot}"], "align_grasp"
    if None in explored:
        return [], "unknown_prior_probe"
    remaining = [f"position_s{k}" for k in range(3) if k != slot and k not in explored]
    return remaining, "unprobed_alternatives" if remaining else "no_remaining_alternative"


def dev_lift(z, fk, j):
    xyz = z["objects"][:, j, :3]*1000
    rise = xyz[:, 2]-xyz[0, 2]
    gap = np.linalg.norm(fk["actual"]-xyz, axis=1)
    loaded = np.any((z["gel"] != 0) | (z["case"] != 0), axis=(1, 2, 4))[:, j]
    loaded[0] = False
    return first((gap <= 60) & loaded & (rise >= 15), 3)


def slot_approaches(fk, n, key):
    if "roots" not in fk:
        return [None]*3
    return [first(np.linalg.norm(fk[key][:n]-fk["roots"][:n, k], axis=1) <= 60, 3)
            for k in range(3)]


def build_events(info, z, fk):
    n = info["n_frames"]
    dev = info["split"] == "dev"
    limit = n if dev else n-15
    force = np.any(z["gel"][1:] != 0, axis=-1).reshape(-1, 2, 3)
    case = np.any(z["case"][1:] != 0, axis=-1).reshape(-1, 2, 3)
    series = tactile_series(z)
    probes = info["events"]
    check(contacts(z["gel"]) == [{k: e[k] for k in
          ("cap", "first_touch_tick", "confirm_tick", "last_tick", "bilateral_tick")}
          for e in probes], "force events")
    approaches = {k: slot_approaches(fk, n, k) for k in ("raw", "sent", "actual")}
    lifts = [dev_lift(z, fk, j) for j in range(3)] if dev else [None]*3
    rows, explored = [], set()
    for i, probe in enumerate(probes):
        j = CAPS.index(probe["cap"])
        cap = probe["cap"]
        slot, evidence, gap = contact_slot(fk, z, probe, j)
        onset = probe["first_touch_tick"]
        stop = (probes[i+1]["first_touch_tick"]+4)//5 if i+1 < len(probes) else n
        cues, role = relevant(slot, cap, explored)
        explored.add(slot)
        image = match_image(probe, force, series, limit)
        action = commitment(z, fk, probe, stop, limit)
        t, last = image["first_read_t"], action["last_adjustable_t"]
        if last is None:
            adjustable, reason = -1, "no_verified_commitment"
        elif t is None:
            adjustable, reason = -1, "no_verified_read_request"
        elif t <= last:
            adjustable, reason = 1, "at_or_before_generating_request"
        else:
            adjustable, reason = 0, "already_generated"
        if t is not None:
            check(probe["start"] <= max(0, t-31) and t < probe["stop"], "cache history")
        failures = []
        if t is None:
            failures.append(image["image_status"])
        if adjustable != 1:
            failures.append(reason)
        if not cues:
            failures.append(role)
        if not info["has_rgb"]:
            failures.append("no_rgb_archive")
        s = slice(onset-1, probe["last_tick"])
        next_probe = next((e for e in probes[i+1:] if e["cap"] != cap), None)
        r = dict(split=info["split"], episode=info["episode"], event_id=probe["event_id"],
                 scene=info["scene"], policy=info["policy"], event_order=i+1,
                 primary=0, cap=cap, slot=None if slot is None else f"s{slot}",
                 first_touch_tick=onset, confirm_tick=probe["confirm_tick"],
                 bilateral_tick=probe["bilateral_tick"], **image, **action,
                 adjustable=adjustable, adjust_reason=reason, tactile_path=int(info["policy"] != "vision")
                 if dev else None, cue_reliable=-1, missing_reason="|".join(failures),
                 blind_id=probe["blind_id"], start=probe["start"], stop=probe["stop"],
                 first_physical=int(i == 0), role=role, primary_cues="|".join(cues),
                 slot_source=evidence, slot_fk_error_mm=gap, first_touch_s=tick_s(onset),
                 confirm_s=tick_s(probe["confirm_tick"]), bilateral_s=tick_s(probe["bilateral_tick"]),
                 bilateral_confirm_tick=(probe["bilateral_tick"]+4 if probe["bilateral_tick"] is not None else None),
                 last_touch_tick=probe["last_tick"], force_proxy_t=aligned_t(onset),
                 force_confirmation_t=aligned_t(probe["confirm_tick"]),
                 touch_source_s=info["origin_s"]+tick_s(onset),
                 confirm_source_s=info["origin_s"]+tick_s(probe["confirm_tick"]),
                 t_source_s=None if t is None else float(z["clock"][t, -1]),
                 left_gel_ticks=int(force[s, 0, j].sum()), right_gel_ticks=int(force[s, 1, j].sum()),
                 both_gel_ticks=int(force[s, :, j].all(1).sum()),
                 case_ticks=int(case[s, :, j].any(1).sum()),
                 raw_approach_s=at(min_known(*approaches["raw"])),
                 raw_approach_slot=(None if min_known(*approaches["raw"]) is None else
                                    f's{approaches["raw"].index(min_known(*approaches["raw"]))}'),
                 approach_source="measured_cap_root" if dev else "estimated_upright_reset_root",
                 cap_approach_s=at(approaches["raw"][slot]) if slot is not None else None,
                 next_distinct_cap=next_probe["cap"] if next_probe else None,
                 reselection_tick=next_probe["first_touch_tick"] if next_probe else None,
                 selected_is_target=int(cap == CAPS[1]), cap_lift_s=at(lifts[j]),
                 first_lift_s=at(min_known(*lifts)), first_lifted=(
                     CAPS[lifts.index(min_known(*lifts))] if min_known(*lifts) is not None else None),
                 placement_geometry_s=at(first(z["placed"], offset=1)) if dev else None,
                 placement_release_s=at(first(z["released"], offset=1)) if dev else None,
                 stable_s=at(first(z["stable"], offset=1)) if dev else None,
                 lift_evidence="loaded_root_15mm_3frames_can_include_tilt" if dev else "no_object_pose",
                 expert_replay_success_step=info.get("replay_success_step"),
                 request_kind="recorded_prefix" if dev else "offline_projection",
                 later_adjustable_requests=json.dumps(list(range(t+4, last+1, 4))) if adjustable == 1 else None)
        rows.append(r)
    eligible = [r for r in rows if r["adjustable"] == r["tactile_reliable"] == 1]
    selected = eligible[0] if eligible else rows[0]
    selected.update(primary=1, primary_status="first_qualified" if eligible else "placeholder")
    return rows, series, approaches
