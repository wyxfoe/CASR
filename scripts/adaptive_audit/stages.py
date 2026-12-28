"""Replay the frozen physical definitions, retaining pixel-derived timing as attributed evidence."""
from __future__ import annotations

import json

import numpy as np

from .core import OBJECTS, check, matches


def read_time(event, z, requests):
    """A remote pad change has to agree with the physical force and actual prefix clock."""
    t = event["read_request_t"]
    if t is None:
        check(event["image_status"] != "matched", "matched pad without a request")
        return None
    u = event["touch_frame"]
    side = ("left", "right").index(event["touch_side"])
    obj = OBJECTS.index(event["cap"])
    a, b = event["first_touch_tick"], event["last_tick"]
    mask = z["gel_force_w"][1:, :, side, obj].reshape(-1, 3)
    ticks = np.flatnonzero(mask[a-1:b].any(1))+a
    first = max(u+1, (event["confirm_tick"]+4)//5)
    check(event["image_status"] == "matched" and not event["ambiguous"] and
          event["touch_confirm_frame"] == u+1 and abs((ticks+4)//5-u).min() <= 1 and
          t == 4*((first+3)//4) and t in requests and u in requests[t]["touch_indices"]
          and json.loads(event["read_rgb_indices"]) == requests[t]["rgb_indices"], "pad/read alignment")
    return t


def decision_timing(events, stats):
    """Temporal opportunities only. No attribution of a policy decision to a gate."""
    stats["early_target"] = (None if stats["selection_target"] in (None, -1)
                             or stats["first_touch_tick"] is None else
                             int(stats["selection_target"] and stats["selection_timing"] == "issued_before_first_touch"))
    stats["target_given_read"] = (stats["selection_target"] if stats["selection_after_read"] == 1 else None)
    for event in events:
        # A new probe after a correct rejection must have a measurable issuing request.
        state = None
        if stats["tactile_path"] and event["reexploration"] == 1:
            start, read = event["next_motion_request_t"], event["read_request_t"]
            state = -1 if read is None or start is None else int(start >= read)
        event["new_motion_after_read"] = state
    values = [event["new_motion_after_read"] for event in events]
    stats.update(new_motion_after_read_num=values.count(1),
                 new_motion_after_read_den=values.count(1)+values.count(0),
                 new_motion_after_read_unknown=values.count(-1),
                 new_motion_after_read_ineligible=values.count(None))


def stages(z, goals, requests, score, mode):
    # Public frozen definitions, without either adaptive scorer or any raw image loader.
    from recog07_freeze_report_events import behavior, placement, tcp

    if mode == "NH":
        requests = {t: dict(r, rgb_indices=[t]*4) for t, r in requests.items()}
    fk = tcp(z)
    stats, events, objects = behavior(z, "vision" if mode == "V" else mode, requests=requests, fk=fk)
    placed, disagreements = placement(z, goals, stats["target_lift_i"])
    if score is not None:
        matches(score["checks"], {k: fk[k] for k in ("fk_um", "fk_urad")}, "Panda FK")
        check(score["objects"] == objects and len(score["events"]) == len(events), "physical events differ")
        check(score["checks"]["official_recheck_disagreements"] == disagreements, "placement recheck differs")
    check(not any(disagreements.values()), "native placement geometry, release or stability disagreement")
    reads = []
    image_fields = {"touch_frame", "touch_confirm_frame", "touch_side", "image_status",
                    "read_request_t", "read_rgb_indices"}
    for e, reported in zip(events, score["events"] if score is not None else []):
        matches(reported, {k: v for k, v in e.items() if k not in image_fields}, "contact event")
        t = read_time(reported, z, requests)
        if t is not None:
            reads.append(t)
        e.update((k, reported[k]) for k in image_fields)
    read = min(reads, default=None)
    fusion = read if mode != "V" else None
    selected = stats["selection_request_t"]
    tick = events[0]["first_touch_tick"] if events else None
    category = ("no_clear_selection" if selected is None else
                "no_confirmed_contact" if tick is None else
                "issued_before_first_touch" if selected*5 < tick else
                "vision_only_after_touch" if mode == "V" else
                "unknown_tactile_arrival" if fusion is None else
                "issued_before_readable_touch" if selected < fusion else "issued_with_readable_touch")
    stats.update(placed, first_read_request_t=read, first_fusion_read_t=fusion, first_touch_tick=tick,
                 first_read_rgb_indices=None if read is None else
                 json.dumps(requests[read]["rgb_indices"], separators=(",", ":")),
                 selection_timing=category, selection_after_read=None if selected is None or fusion is None
                 else int(selected >= fusion), no_clear_selection=int(stats["selection_target"] in (None, -1)),
                 correct_lift_without_success=int(stats["correct_lift"] and not goals[-1]["success"]),
                 placement_den=stats["correct_lift"])
    for name in ("rejection", "reexploration", "repeated"):
        stats[name+"_ineligible"] = sum(e[name] is None for e in events)
    q, arm, fingers = (z[k].astype(float) for k in ("joints", "arm_processed", "finger_processed"))
    delta = np.diff(np.vstack([q[0, :7], arm]), axis=0)*1000
    norm = np.linalg.norm(delta, axis=1)
    faults = np.flatnonzero((abs(delta) > [37, 70, 38, 62, 16, 25, 52]).any(1) | (norm > 94))
    gap = 1000*(fingers-q[1:, 7:])
    stats.update(continuous=int(not faults.size), discontinuities=int(faults.size),
                 first_jump_t=int(faults[0]) if faults.size else None,
                 peak_joint_step_mrad=float(abs(delta).max()), peak_l2_step_mrad=float(norm.max()),
                 arm_mae_mrad=float(abs(arm-q[1:, :7]).mean()*1000), finger_mae_mm=float(abs(gap).mean()),
                 opening_mae_mm=float(abs(gap.sum(1)).mean()))
    if score is not None:
        matches(score["episode"], stats, "Recog recomputation")
    decision_timing(events, stats)
    return stats, events


def visibility(score, requests, xyz, selection, read, slot):
    """Reassemble the opportunity counts from two-camera annotations and actual input indices."""
    data = score.get("visibility", {})
    status = data.get("status", "insufficient_evidence")
    if status != "measured":
        check(status == "insufficient_evidence" or (status == "no_clear_selection" and selection is None),
              "inconsistent visibility status")
        return dict(visibility=status), []
    check(selection in requests and data["target_slot"] == slot, "wrong selection or target")
    if not data.get("registration_valid"):
        return dict(visibility="insufficient_evidence"), []

    def measure(i):
        annotation = data["evidence"][str(i)]
        a, b = (annotation[k]["visible"] for k in ("agentview", "wristview"))
        check({a, b} <= {-1, 0, 1}, "invalid visibility")
        value = 1 if 1 in (a, b) else 0 if a == b == 0 else -1
        check(value == annotation["either"], "binocular consensus")
        return value

    before = data["before_selection"]
    reported = before["rows"] + [data["at_selection"]]
    ticks = sorted(i for i in requests if i <= selection)
    check([r["t"] for r in reported] == ticks, "missing visibility requests")
    rows = []
    for t, report in zip(ticks, reported):
        past = sorted({i for i in requests[t]["history_source_indices"] if i < t})
        current = measure(t)
        hidden = current == 0
        seen = [i for i in past if hidden and measure(i) == 1]
        unknown = [i for i in past if hidden and measure(i) == -1]
        recovered = True if seen else False if hidden and past and not unknown else None
        row = dict(t=t, current=current, hidden_both=hidden, past=past, visible_past=seen,
                   unknown_past=unknown, history_supplies_position=recovered,
                   at_or_after_read=None if read is None else t >= read)
        matches(report, row, "history opportunity")
        dist = [float(np.linalg.norm(xyz[t]-xyz[i])*1000) for i in seen]
        check(np.allclose(dist, report["displacement_mm"]), "wrong target displacement")
        rows.append(dict(**row, displacement_mm=dist, selection_request=t == selection))
    prior = rows[:-1]
    positive = [r["t"] for r in prior if r["history_supplies_position"] is True]
    uncertain = [r["t"] for r in prior if r["current"] == -1 or
                 (r["hidden_both"] and r["past"] and r["history_supplies_position"] is None)]
    eligible = sum(r["history_supplies_position"] is not None for r in prior)
    matches(before, dict(requests=len(prior), with_past=sum(bool(r["past"]) for r in prior),
                         hidden=sum(r["hidden_both"] for r in prior), eligible=eligible,
                         supported_t=positive, uncertain_t=uncertain), "history summary")
    return dict(visibility="remote_annotations", history_before_n=len(prior), history_eligible=eligible,
                history_positive=len(positive), history_unknown=len(uncertain),
                history_at_selection=rows[-1]["history_supplies_position"]), rows
