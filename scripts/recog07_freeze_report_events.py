"""Offline Recog 07 event attribution on complete, validated single-episode traces.

All times are zero-based except force ticks (1..5T). A value of -1 is unknown,
None is inapplicable. The official verdict is never used to infer a choice.
"""
from __future__ import annotations

import json

import numpy as np

from ovtm_audit_signals import norm, pose_window, rotation, tcp
from timeline_recog_audit import bounded_first, lift_masks
from timeline_recog_collect import contacts
from timeline_recog_events import first, match_image, tactile_series
from timeline_recog_inputs import CAPS

TARGET = "cap_horizontal"
UNKNOWN = -1
EVENT_METRICS = ("rejection", "reexploration", "repeated")


def boundary(tick):
    return (tick + 4) // 5


def states_with_load(z):
    loaded = np.any((z["gel_force_w"] != 0) | (z["case_force_w"] != 0), axis=(1, 2, 4))
    loaded[0] = False
    return loaded


def withdrawal(z, loaded, probe, end):
    """Return the first of three unloaded post-command states before end."""
    lo = boundary(probe["last_tick"]) + 1
    if lo + 3 > end:
        return None
    ref = boundary(probe["first_touch_tick"])
    idx = np.arange(lo, end)
    high = (z["ee"][idx, 2].astype(float) - float(z["ee"][ref, 2])) * 1000 >= 15
    opened = z["finger_processed"][idx-1].astype(float).sum(1) * 1000 > 40
    actual = z["joints"][idx, 7:].astype(float).sum(1) * 1000 > 40
    clear = ~loaded[idx, CAPS.index(probe["cap"])]
    return first(high & opened & actual & clear, 3, lo)


def probes(z, loaded):
    """Preserve short-gap force runs and group returns with no evidenced withdrawal."""
    events = []
    for run in contacts(z["gel_force_w"]):
        start = boundary(run["first_touch_tick"])
        prev = events[-1] if events else None
        if (prev and prev["cap"] == run["cap"]
                and withdrawal(z, loaded, prev, start) is None):
            prev["force_runs"].append(run)
            prev["last_tick"] = run["last_tick"]
            if prev["bilateral_tick"] is None:
                prev["bilateral_tick"] = run["bilateral_tick"]
            continue
        events.append(dict(run, event=len(events)+1, start_i=start, ambiguous=False,
                           force_runs=[run]))
    for k, e in enumerate(events):
        for other in events[k+1:]:
            if (other["first_touch_tick"] > e["last_tick"]
                    and other["start_i"] != e["start_i"]):
                break
            if e["cap"] != other["cap"]:
                other["ambiguous"] = e["ambiguous"] = True
        e["end_i_exclusive"] = (events[k+1]["start_i"] if k+1 < len(events)
                                else len(z["joints"]))
    return events


def attempt(fk, xyz, loaded, opening, start, end):
    """Find a closed commanded pull anchored at an observed load of this cap."""
    best = None
    for b in np.flatnonzero(loaded[start:end]) + start:
        if norm(fk["actual"][b]-xyz[b]) > 60:
            continue
        # Every confirming post-state must be inside this probe.
        stop = min(b+10, end-1, len(opening))
        held = np.logical_and.accumulate(opening[b:stop] <= 40)
        raised = fk["sent"][b:stop, 2] - fk["actual"][b, 2] >= 15
        t = first(held & raised, 3, int(b))
        if t is not None and (best is None or t < best):
            best = t
    return best


def approach(fk, xyz, begin, end):
    """Three issued targets near the next object and measured progress toward it."""
    if begin + 3 > end:
        return None
    d = norm(fk["actual"]-xyz)
    sent = norm(fk["sent"]-xyz[:-1])
    for t in range(begin, end-2):
        if (np.all(sent[t:t+3] <= 60) and d[t+1] < d[t] and d[t+3] < d[t]):
            return t
    return None


def issuing(t):
    return 4 * (t // 4) if t is not None else None


def request_fields(row, label, r, requests):
    """Never approximate a missing request with a later or neighboring record."""
    req = requests.get(r)
    row[label+"_request_t"] = r if req is not None else None
    row[label+"_rgb_indices"] = (json.dumps(req["rgb_indices"], separators=(",", ":"))
                                if req is not None else None)


def _selection(candidates, ambiguous_states):
    if not candidates:
        return ("unknown" if ambiguous_states else "none"), None, None
    t = min(c[0] for c in candidates)
    tied = [c for c in candidates if c[0] == t]
    if len({c[1] for c in tied}) != 1 or any(i <= t+1 for i in ambiguous_states):
        return "unknown", None, None
    return tied[0][1], t, "+".join(sorted({c[2] for c in tied}))


def _touch(z, touch):
    if touch is None or len(touch) < 12:
        return None
    return tactile_series(dict(touch=touch, gel=z["gel_force_w"], case=z["case_force_w"]))


def _local(z, fk, e, loaded, masks, series, forces, requests, opened):
    j = CAPS.index(e["cap"])
    start, end = e["start_i"], e["end_i_exclusive"]
    a, b = e["first_touch_tick"], e["last_tick"]
    image = match_image(e, forces, series, len(opened))
    if e["ambiguous"]:
        image.update(first_read_t=None, image_status="ambiguous_probe")
    if image["first_read_t"] is not None and image["first_read_t"] not in requests:
        image.update(first_read_t=None, image_status="missing_request")
    e.update(first_touch_s=a/100, confirm_s=e["confirm_tick"]/100, last_touch_s=b/100,
             gel_ticks=int(forces[a-1:b, :, j].any(1).sum()),
             force_intervals=json.dumps([[r["first_touch_tick"], r["last_tick"]]
                                        for r in e.pop("force_runs")], separators=(",", ":")),
             image_status=image["image_status"], touch_frame=image["touch_frame"],
             touch_confirm_frame=image["touch_confirm_frame"], touch_side=image["touch_side"])
    request_fields(e, "read", image["first_read_t"], requests)
    lift, bottom = (bounded_first(mask, start, end) for mask in masks[j])
    release = withdrawal(z, loaded, e, end)
    pull = attempt(fk, z["objects"][:, j, :3].astype(float)*1000, loaded[:, j],
                   opened, start, end)
    e.update(lift_i=lift, bottom_lift_i=bottom, attempt_t=pull, withdrawal_i=release,
             withdrawal_confirm_i=release+2 if release is not None else None)
    request_fields(e, "attempt", issuing(pull), requests)
    request_fields(e, "withdrawal", issuing(release-1) if release is not None else None, requests)


def _subsequent(events, z, fk, requests):
    explored, excluded = set(), set()
    uncertain = False
    for k, e in enumerate(events):
        cap = e["cap"]
        nxt = events[k+1] if k+1 < len(events) else None
        explored.add(cap)
        e["next_cap"] = nxt["cap"] if nxt else None
        e["repeated"] = None
        if uncertain or e["ambiguous"]:
            e["repeated"] = UNKNOWN
        elif excluded:
            e["repeated"] = int(cap in excluded)
        withdrew = e["withdrawal_i"] is not None
        if e["ambiguous"]:
            uncertain = True
        elif withdrew:
            excluded.add(cap)
        e["rejection"] = e["reexploration"] = e["next_motion_t"] = None
        if cap != TARGET:
            e["rejection"] = (UNKNOWN if e["ambiguous"] else
                              int(withdrew and e["lift_i"] is None))
        if e["rejection"] == 1:
            if nxt is None:
                e["reexploration"] = 0
            elif nxt["ambiguous"]:
                e["reexploration"] = UNKNOWN
            else:
                e["reexploration"] = int(nxt["cap"] not in explored)
                if nxt["cap"] != cap:
                    j = CAPS.index(nxt["cap"])
                    xyz = z["objects"][:, j, :3].astype(float) * 1000
                    e["next_motion_t"] = approach(fk, xyz, e["withdrawal_confirm_i"], nxt["start_i"])
        request_fields(e, "next_motion", issuing(e["next_motion_t"]), requests)


def count_events(events):
    counts = {}
    for name in EVENT_METRICS:
        values = [e[name] for e in events]
        counts.update({name+"_num": values.count(1), name+"_den": values.count(1)+values.count(0),
                       name+"_unknown": values.count(UNKNOWN)})
    return counts


def _identity(cap):
    if cap == "unknown":
        return UNKNOWN
    return None if cap == "none" else int(cap == TARGET)


def behavior(z, mode, *, requests=None, touch=None, fk=None):
    """Measure probes, physical lifts and attempted selection without a final label."""
    if fk is None:
        fk = tcp(z)
    requests = requests or {}
    loaded = states_with_load(z)
    events = probes(z, loaded)
    forces = (z["gel_force_w"][1:] != 0).any(-1).reshape(-1, 2, len(CAPS))
    series = _touch(z, touch)
    opening = z["finger_processed"].astype(float).sum(1) * 1000
    masks, candidates, objects = [], [], []
    for j, cap in enumerate(CAPS):
        mask = lift_masks(z["objects"][:, j], fk["actual"], loaded[:, j])
        masks.append(mask)
        lift, bottom = (first(m, 3) for m in mask)
        objects.append(dict(cap=cap, lift_i=lift, bottom_lift_i=bottom))
        if lift is not None:
            candidates.append((lift-1, cap, "loaded_root15"))
    for e in events:
        _local(z, fk, e, loaded, masks, series, forces, requests, opening)
        if e["attempt_t"] is not None:
            candidates.append((e["attempt_t"], e["cap"], "closed_pull"))
        e["tactile_path"] = int(mode != "vision")
    _subsequent(events, z, fk, requests)
    ambiguous = [e["start_i"] for e in events if e["ambiguous"]]
    selected, t, source = _selection(candidates, ambiguous)
    probed = events[0]["cap"] if events else "none"
    if events and events[0]["ambiguous"]:
        probed = "unknown"
    target = objects[CAPS.index(TARGET)]
    row = dict(probes=len(events), ambiguous_probes=len(ambiguous), first_probe=probed,
               first_probe_target=_identity(probed), selection=selected, selection_t=t,
               selection_source=source, selection_target=_identity(selected),
               target_lift_i=target["lift_i"], target_bottom_lift_i=target["bottom_lift_i"],
               correct_lift=int(target["lift_i"] is not None), tactile_path=int(mode != "vision"),
               **count_events(events))
    request_fields(row, "selection", issuing(t), requests)
    read = min((e["read_request_t"] for e in events if e["read_request_t"] is not None),
               default=None)
    request_fields(row, "first_read", read, requests)
    row["first_fusion_read_t"] = read if mode != "vision" else None
    rejected = next((e for e in events if e["rejection"] == 1), {})
    row["first_rejection_i"] = rejected.get("withdrawal_i")
    row["first_rejection_confirm_i"] = rejected.get("withdrawal_confirm_i")
    request_fields(row, "first_rejection", rejected.get("withdrawal_request_t"), requests)
    motion = next((e for e in events if e["next_motion_t"] is not None), {})
    row["first_next_motion_t"] = motion.get("next_motion_t")
    request_fields(row, "first_next_motion", motion.get("next_motion_request_t"), requests)
    return row, events, objects


def placement(z, goals, lift_i):
    """Cross-check native geometry, release and the complete stability window.

    Return discrepancies separately. Never replace the official result with
    recomputed success or assign success from the eventual object position.
    """
    n = len(z["joints"])
    bowl = z["destination"]
    if not np.allclose(bowl[:, 4:7], 0., atol=1e-6, rtol=0):
        raise ValueError("unexpected destination orientation")
    geometry = np.ones(n, dtype=bool)
    geometry[0] = False
    target_i = CAPS.index(TARGET)
    for j, cap in enumerate(CAPS):
        obj = z["objects"][:, j]
        orient = rotation(obj[:, 3:7])
        center = (obj[:, :3].astype(float)-bowl[:, :3])*1000 + orient.apply([0, 0, 12])
        bottom = center[:, 2] - abs(orient.as_matrix()[:, 2, :]) @ [21.5, 21.5, 12]
        inside = ((norm(center[:, :2]) <= 18) & (center[:, 2] <= 28.16645)
                  & (bottom >= .00195-3))
        geometry &= inside if cap == TARGET else ~inside
    free = np.ones(n, dtype=bool)
    for name in ("gel_force_w", "case_force_w"):
        free &= ~(z[name][:, -1, :, target_i] != 0).any((1, 2))
    released = geometry & free
    target = z["objects"][:, target_i]
    stable = pose_window(released, target[:, :3].astype(float)*1000,
                         rotation(target[:, 3:7]), 5, .1, ticks=10)
    geo_log = np.r_[False, ["target_released" in g for g in goals]]
    rel_log = np.r_[False, [g.get("target_released", False) for g in goals]]
    passed = np.r_[False, [g["success"] for g in goals]]
    mismatches = {name: np.flatnonzero(recalc != reported).tolist()
                  for name, recalc, reported in (("geometry", geometry, geo_log),
                                                 ("released", released, rel_log),
                                                 ("stable", stable, passed))}
    result = dict(geometry_i=first(geo_log), released_i=first(rel_log), stable_i=first(passed),
                  placement=(None if lift_i is None else
                             int(bool(passed[-1]) and n-1 >= lift_i+2)))
    return result, mismatches
