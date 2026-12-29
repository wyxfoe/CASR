"""Rebuild the physical stages from raw controls, contact ticks and goals.

The archived same-pad image match is a sensor observation. When RGB buffers have
migrated we can still check its force alignment and the first eligible request.
"""
import json
import math

import numpy as np

from scripts.paper_nf.F.native import CAPS, rotations

from ..identity import require
from .common import match

COUNTED = ("rejection", "reexploration", "repeated")
TIMES = ("target_lift_i", "geometry_i", "released_i", "stable_i")
STAGES = ("no_correct_lift", "no_geometry", "no_release", "not_stable")


def stage(row):
    if row["success"]:
        return "success"
    return next(name for t, name in zip(TIMES, STAGES) if row[t] is None)


def motion(z):
    arm, joints = z["arm_processed"].astype(float), z["joints"].astype(float)
    steps = np.diff(arm, axis=0, prepend=joints[:1, :7])*1000
    jumps = np.flatnonzero((np.abs(steps) > [37, 70, 38, 62, 16, 25, 52]).any(1)
                           | (np.linalg.norm(steps, axis=1) > 94))
    return dict(continuous=int(not len(jumps)), discontinuities=len(jumps),
                first_jump_t=int(jumps[0]) if len(jumps) else None,
                arm_mae_mrad=float(np.abs(arm-joints[1:, :7]).mean()*1000))


def runs(mask, length):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b-a >= length]


def first3(mask, start=0, stop=None):
    found = runs(mask[start:stop], 3)
    return start+found[0][0] if found else None


def sent_positions(z):
    """Independent Panda modified DH transform, anchored at the first tool pose."""
    from scipy.spatial.transform import Rotation

    def fk(q):
        base = z["robot_base"][:len(q)]
        mat = rotations(base[:, 3:7])
        pos = base[:, :3].astype(float)
        for i, (a, d, alpha) in enumerate(zip([0, 0, 0, .0825, -.0825, 0, .088],
                                              [.333, 0, .316, 0, .384, 0, 0],
                                              [0, -1, 1, 1, -1, 1, 1])):
            mat = mat @ Rotation.from_euler("x", alpha*np.pi/2).as_matrix()
            pos += mat @ [a, 0, d]
            mat = mat @ Rotation.from_euler("z", q[:, i]).as_matrix()
        return pos, mat

    pos, rot = fk(z["joints"])
    offset = rot[0].T @ (z["ee"][0, :3] - pos[0])
    require(np.max(np.linalg.norm(pos + rot @ offset - z["ee"][:, :3], axis=1)) < 1e-5,
            "observed tool kinematics")
    sent, axis = fk(z["arm_processed"])
    return (sent + axis @ offset)*1000


def lift_masks(z, loaded, xyz):
    axis = rotations(z["objects"][..., 3:7])[..., 2, :]
    high = xyz[..., 2] - xyz[0, :, 2]
    bottom = high + 12*axis[..., 2] - np.abs(axis) @ [21.5, 21.5, 12.]
    held = loaded & (np.linalg.norm(xyz - z["ee"][:, None, :3]*1000, axis=-1) <= 60)
    return held & (high >= 15), held & (bottom >= 15)


def gel_runs(force):
    found = []
    for j, cap in enumerate(CAPS):
        merged = []
        for a, b in runs(force[:, :, j].any(1), 5):
            if merged and a-merged[-1][1] < 10:
                a = merged.pop()[0]
            merged.append((a, b))
        found.extend((a+1, b, cap) for a, b in merged)
    return sorted(found)


def timing(issued, first_tick, tactile, arrival):
    if issued is None:
        return "no_clear_selection"
    if first_tick is None:
        return "no_confirmed_contact"
    if 5*issued < first_tick:
        return "issued_before_first_touch"
    if not tactile:
        return "vision_only_after_touch"
    if arrival is None:
        return "unknown_tactile_arrival"
    return "issued_with_readable_touch" if issued >= arrival else "issued_before_readable_touch"


def pad_onsets(pads, z):
    if pads is None:
        return None
    change = np.abs(pads - np.median(pads[:12], axis=0))
    active = (change.mean(axis=(2, 3)) >= 1) & ((change >= 5).sum(axis=(2, 3)) >= 24)
    if len(pads) < 12 or active[:12].any() or any(np.any(z[k][:12]) for k in ("gel_force_w", "case_force_w")):
        return []
    return [(a, side) for side in range(2) for a, _ in runs(active[:, side], 2)]


def read_time(event, force, steps, onsets=None):
    if onsets is not None and not event["ambiguous"]:
        a, b = event["first_touch_tick"], event["last_tick"]
        cap = CAPS.index(event["cap"])
        matches = []
        for frame, side in onsets:
            ticks = np.flatnonzero(force[a-1:b, side, cap])+a
            indices = (ticks+4)//5
            if np.any((indices < steps) & (np.abs(indices-frame) <= 1)):
                matches.append((frame, side))
        if matches:
            t, side = min(matches)
            match(event, touch_frame=t, touch_side=("left", "right")[side], touch_confirm_frame=t+1)
            ready = ((max(t+1, (a+8)//5)+3)//4)*4
            if ready < steps and t >= ready-31:
                match(event, image_status="matched", read_request_t=ready)
            else:
                match(event, image_status="no_later_complete_request", read_request_t=None)
        else:
            match(event, touch_frame=None, touch_side=None, touch_confirm_frame=None, read_request_t=None)
    if event["image_status"] != "matched":
        require(event["image_status"] in ("no_new_matched_pair", "ambiguous_probe", "missing_request",
                "unstable_or_loaded_reference", "no_later_complete_request", "no_tactile_archive")
                and event["read_request_t"] is None, "unidentified tactile observation")
        return None
    frame = event["touch_frame"]
    require(type(frame) is int and 0 <= frame < steps and not event["ambiguous"], "readable image")
    a, b = event["first_touch_tick"], event["last_tick"]
    axis = ("left", "right").index(event["touch_side"])
    ticks = np.flatnonzero(force[a-1:b, axis, CAPS.index(event["cap"])])+a
    require(np.any(np.abs((ticks+4)//5-frame) <= 1), "unaligned tactile onset")
    tick = max(frame+1, (a+8)//5)
    ready = ((tick+3)//4)*4
    require(ready < steps and ready-frame <= 31, "outside tactile window")
    match(event, touch_confirm_frame=frame+1, read_request_t=ready)
    return ready


def select(events, objects):
    candidates = [(v["lift_i"]-1, v["cap"], "loaded_root15") for v in objects if v["lift_i"] is not None]
    candidates += [(e["attempt_t"], e["cap"], "closed_pull") for e in events if e["attempt_t"] is not None]
    ambiguous = [e["start_i"] for e in events if e["ambiguous"]]
    if not candidates:
        return ("unknown" if ambiguous else "none"), None, None
    t = min(candidates)[0]
    tied = [(name, why) for tick, name, why in candidates if tick == t]
    if any(i <= t+1 for i in ambiguous) or len({name for name, _ in tied}) != 1:
        return "unknown", None, None
    return tied[0][0], t, "+".join(sorted({why for _, why in tied}))


def observed_events(z, score, tactile, pads=None):
    events = score["events"]
    xyz = z["objects"][..., :3].astype(float)*1000
    force = (z["gel_force_w"][1:] != 0).any(-1).reshape(-1, 2, 3)
    load = ((z["gel_force_w"] != 0) | (z["case_force_w"] != 0)).any((1, 2, 4))
    load[0] = False
    lifted, bottom = lift_masks(z, load, xyz)
    objects = [dict(cap=c, lift_i=first3(lifted[:, j]), bottom_lift_i=first3(bottom[:, j]))
               for j, c in enumerate(CAPS)]
    match(score, objects=objects)
    onsets = pad_onsets(pads, z)
    steps = len(z["success"])
    sent = sent_positions(z)
    tcp = z["ee"][:, :3]*1000
    width = z["finger_processed"].astype(float).sum(1)*1000
    measured = z["joints"][:, 7:].astype(float).sum(1)*1000
    def withdrawal(start, last, stop, j):
        up = (z["ee"][:, 2].astype(float) - float(z["ee"][start, 2]))*1000 >= 15
        open_hand = (measured > 40) & np.r_[False, width > 40]
        return first3(up & open_hand & ~load[:, j], (last+4)//5+1, stop)

    # Same-cap runs form one probe until a three-state withdrawal is observable.
    groups = []
    for a, b, cap in gel_runs(force):
        if groups and groups[-1][0] == cap:
            spans = groups[-1][1]
            if withdrawal((spans[0][0]+4)//5, spans[-1][1], (a+4)//5, CAPS.index(cap)) is None:
                spans.append([a, b])
                continue
        groups.append((cap, [[a, b]]))
    require([(e["cap"], json.loads(e["force_intervals"])) for e in events] == groups,
            "lost, split or duplicated contact")
    seen, excluded = set(), set()
    uncertain = False
    reads = []
    for i, e in enumerate(events):
        cap = e["cap"]
        j = CAPS.index(cap)
        intervals = json.loads(e["force_intervals"])
        a, b = intervals[0][0], intervals[-1][1]
        start = (a+4)//5
        nxt = events[i+1] if i+1 < len(events) else None
        stop = nxt["start_i"] if nxt else steps+1
        ambiguous = any(o["cap"] != cap and (o["start_i"] == start or
                        o["first_touch_tick"] <= b and o["last_tick"] >= a) for o in events)
        match(e, event=i+1, first_touch_tick=a, confirm_tick=a+4, last_tick=b,
              start_i=start, end_i_exclusive=stop, ambiguous=ambiguous, tactile_path=int(tactile),
              next_cap=nxt["cap"] if nxt else None, gel_ticks=int(force[a-1:b, :, j].any(1).sum()))
        bilateral = [left+u for left, right in intervals
                     for u, _ in runs(force[left-1:right, :, j].all(1), 5)]
        match(e, bilateral_tick=min(bilateral, default=None), first_touch_s=a/100,
              last_touch_s=b/100, confirm_s=(a+4)/100)
        read = read_time(e, force, steps, onsets)
        if read is not None:
            reads.append(read)
        release = withdrawal(start, b, stop, j)
        lift = first3(lifted[:, j], start, stop)
        anchor = (np.linalg.norm(tcp-xyz[:, j], axis=1) <= 60) & load[:, j]
        pulls = []
        for k in np.flatnonzero(anchor[start:stop])+start:
            end = min(k+10, stop-1, steps)
            held = np.logical_and.accumulate(width[k:end] <= 40)
            pick = first3(held & (sent[k:end, 2]-tcp[k, 2] >= 15))
            if pick is not None:
                pulls.append(int(k)+pick)
        pull = min(pulls, default=None)
        seen.add(cap)
        repeat = -1 if uncertain or ambiguous else int(cap in excluded) if excluded else None
        if ambiguous:
            uncertain = True
        elif release is not None:
            excluded.add(cap)
        rejection = None if j == 1 else -1 if ambiguous else int(release is not None and lift is None)
        explore = None
        turn = None
        if rejection == 1:
            explore = -1 if nxt and nxt["ambiguous"] else int(nxt is not None and nxt["cap"] not in seen)
            if nxt and not nxt["ambiguous"] and nxt["cap"] != cap:
                target = xyz[:, CAPS.index(nxt["cap"])]
                near = np.linalg.norm(sent-target[:-1], axis=1) <= 60
                dist = np.linalg.norm(tcp-target, axis=1)
                turn = next((t for t in range(release+2, stop-2) if near[t:t+3].all()
                             and dist[t+1] < dist[t] and dist[t+3] < dist[t]), None)
        match(e, attempt_t=pull, lift_i=lift, bottom_lift_i=first3(bottom[:, j], start, stop),
              withdrawal_i=release, withdrawal_confirm_i=None if release is None else release+2,
              rejection=rejection, reexploration=explore, repeated=repeat, next_motion_t=turn)
        for key, tick in (("attempt", pull), ("withdrawal", None if release is None else release-1),
                          ("next_motion", turn)):
            match(e, **{key+"_request_t": None if tick is None else tick//4*4})
    return min(reads, default=None), select(events, objects)


def stages(z, score, parent, requests, pads=None):
    tactile = parent != "V"
    events = score["events"]
    read, (choice, t, source) = observed_events(z, score, tactile, pads)
    planned = None if t is None else t//4*4
    probe = ("unknown" if events[0]["ambiguous"] else events[0]["cap"]) if events else "none"

    def target(name):
        return None if name == "none" else -1 if name == "unknown" else int(name == CAPS[1])

    movement = motion(z)
    arm = movement.pop("arm_mae_mrad")
    require(math.isclose(arm, score["episode"]["arm_mae_mrad"], abs_tol=1e-9), "arm tracking")
    rejection = next((e for e in events if e["rejection"] == 1), {})
    turn = next((e for e in events if e["next_motion_t"] is not None), {})
    first_tick = events[0]["first_touch_tick"] if events else None
    arrival = read if tactile else None
    values = dict(probes=len(events), ambiguous_probes=sum(e["ambiguous"] for e in events),
                  first_probe=probe, first_probe_target=target(probe), selection=choice,
                  selection_target=target(choice), selection_source=source, selection_t=t,
                  selection_request_t=planned, first_touch_tick=first_tick, first_read_request_t=read,
                  first_fusion_read_t=arrival, tactile_path=int(tactile),
                  first_rejection_confirm_i=rejection.get("withdrawal_confirm_i"),
                  first_rejection_request_t=rejection.get("withdrawal_request_t"),
                  first_next_motion_t=turn.get("next_motion_t"),
                  first_next_motion_request_t=turn.get("next_motion_request_t"),
                  selection_after_read=int(planned >= arrival) if planned is not None and arrival is not None else None,
                  no_clear_selection=int(choice in ("unknown", "none")), **movement)
    for name in COUNTED:
        flags = [e[name] for e in events]
        for suffix, count in (("num", flags.count(1)), ("den", flags.count(1)+flags.count(0)),
                              ("unknown", flags.count(-1)), ("ineligible", flags.count(None))):
            values[f"{name}_{suffix}"] = count
    match(score["episode"], **values, selection_timing=timing(planned, first_tick, tactile, arrival),
          target_bottom_lift_i=score["objects"][1]["bottom_lift_i"],
          first_rejection_i=rejection.get("withdrawal_i"))
    for record in (score["episode"], *events):
        for field, tick in record.items():
            if not field.endswith("_request_t"):
                continue
            if tick is not None:
                require(tick in requests, "event request outside clock")
            expected = None if tick is None else requests[tick]
            match(record, **{field.removesuffix("_request_t")+"_rgb_indices": expected})
    flags = []
    for event in events:
        motion_t, read_t = event["next_motion_request_t"], event["read_request_t"]
        if not tactile or event["reexploration"] != 1 or motion_t is None:
            flags.append(None)
        else:
            flags.append(-1 if read_t is None else int(motion_t >= read_t))
    return dict(**values, arm_mae_mrad=arm, new_motion_after_read_num=flags.count(1),
                new_motion_after_read_den=flags.count(1)+flags.count(0),
                new_motion_after_read_unknown=flags.count(-1), new_motion_after_read_ineligible=flags.count(None))
