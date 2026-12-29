"""Attribute original position judgements and behaviour to issued requests, never to future frames."""
from __future__ import annotations

import json

from .frozen import TARGET, binocular, check, clock, identity, joined, number, unique


def position(now, past, visible, unresolved):
    if now is None:
        return "unannotated"
    if now == 1:
        return "current"
    if now == -1:
        return "unknown"
    if not past:
        return "no_past"
    if visible:
        return "history_only"
    return "unknown" if unresolved else "neither"


def evidence(q, views, ann, after):
    t = q["t"]
    past = sorted({j for j in q["history_source_indices"] if j < t})
    agent, wrist, now = None, None, None
    visible, uncertain = [], []
    if ann is not None:
        agent, wrist = views[t]
        now = binocular(agent, wrist)
        if now == 0:
            visible = [j for j in past if binocular(*views[j]) == 1]
            uncertain = [j for j in past if binocular(*views[j]) == -1]
        check(int(ann["current"]) == now and ann["hidden_both"] == str(now == 0)
              and json.loads(ann["past"]) == past and json.loads(ann["visible_past"]) == visible
              and json.loads(ann["unknown_past"]) == uncertain
              and ann["at_or_after_read"] == (str(bool(after)) if after is not None else ""),
              f"view or read mismatch at {t}")
    state = position(now, past, visible, uncertain)
    if ann:
        vote = {"history_only": "True", "neither": "False"}.get(state, "")
        check(vote == ann["history_supplies_position"], f"history disagrees at {t}")
    return dict(past_distinct=len(past), current_agent=agent, current_wrist=wrist, current=now,
                position=state, visible_past=joined(visible), unknown_past=joined(uncertain),
                latest_visible=max(visible, default=None))


def issue(command, request, steps):
    if command is None:
        check(request is None, "orphan request")
    else:
        check(0 <= command < steps and request == (command // 4) * 4, "wrong issuing request")


def check_events(e, contacts):
    steps = int(e["steps"])
    issue(number(e["selection_t"]), number(e["selection_request_t"]), steps)
    turns = []
    reads = []
    for i, c in enumerate(contacts):
        check(int(c["event"]) == i + 1 and identity(c) == identity(e), "contact identity")
        read = number(c["read_request_t"])
        if read is not None:
            pad = int(c["touch_frame"])
            boundary = max((int(c["confirm_tick"]) + 4) // 5, pad + 1)
            check(c["image_status"] == "matched" and int(c["touch_confirm_frame"]) == pad + 1
                  and read == 4 * ((boundary + 3) // 4) and read < steps and pad >= read - 31,
                  "wrong touch confirmation")
            reads.append(read)
        release = number(c["withdrawal_i"])
        issue(release - 1 if release is not None else None, number(c["withdrawal_request_t"]), steps)
        issue(number(c["attempt_t"]), number(c["attempt_request_t"]), steps)
        turn = number(c["next_motion_t"])
        issue(turn, number(c["next_motion_request_t"]), steps)
        if turn is not None:
            check(i + 1 < len(contacts) and c["rejection"] == "1" and int(c["withdrawal_confirm_i"]) <= turn
                  and c["cap"] != c["next_cap"] == contacts[i + 1]["cap"], "invalid turn")
            turns.append(c)
    read = min(reads, default=None)
    first = turns[0] if turns else {}
    check(number(e["first_read_request_t"]) == read
          and number(e["first_fusion_read_t"]) == (None if e["mode"] == "V" else read)
          and e["first_next_motion_request_t"] == first.get("next_motion_request_t", "")
          and e["first_next_motion_t"] == first.get("next_motion_t", ""), "episode clock mismatch")
    return unique(turns, lambda c: int(c["next_motion_request_t"]))


def retained(t, c):
    """Require the original aligned rising image pair and force confirmation, not just elapsed time."""
    read = number(c["read_request_t"])
    return read is not None and read <= t and int(c["touch_frame"]) >= t - 31


def prior_status(t, latest, annotated):
    if latest is None:
        return "none_observed" if annotated else "unannotated"
    return "expired" if t - latest > 31 else "retained"


def actions(e, contacts):
    """Post-hoc command labels, prioritizing choice if it coincides with a pull."""
    events = []
    if e["selection_t"]:
        events.append((int(e["selection_t"]), "choice", e["selection"]))
    for c in contacts:
        if c["withdrawal_i"]:
            label = "reject" if c["rejection"] == "1" else "withdraw"
            events.append((int(c["withdrawal_i"]) - 1, label, c["cap"]))
        if c["attempt_t"]:
            events.append((int(c["attempt_t"]), "pull", c["cap"]))
        if c["next_motion_t"]:
            events.append((int(c["next_motion_t"]), "turn", c["next_cap"]))
    return sorted(events)


def requests(e, key, contacts, annotations, views, *, increment=False, additional=(), with_distances=False):
    turns = check_events(e, contacts)
    ann = unique(annotations, lambda r: int(r["t"]))
    sel = number(e["selection_request_t"])
    read = number(e["first_fusion_read_t"])
    check(not increment or (sel is None and e["mode"] == "NF"), "unexpected no-choice increment")
    expected = range(0, int(e["steps"]), 4) if increment else range(0, sel + 1 if sel is not None else 0, 4)
    check(sorted(ann) == list(expected), f"unexpected annotation times {key}")
    more = unique(additional, lambda r: int(r["t"]))
    if more:
        times = range(0, int(e["steps"]), 4) if sel is None else sorted(t for t in turns if t > sel)
        check(e["mode"] != "NF" and not increment and not more.keys() & ann.keys()
              and sorted(more) == list(times), f"wrong additional coverage {key}")
    behaviour = actions(e, contacts)
    previous_pairs = set()
    latest = last_hit = None
    for q in clock(e["mode"], int(e["steps"])):
        t = q["t"]
        phase = ("no_choice" if sel is None else "before" if t < sel else "choice" if t == sel else "after")
        row = ann.get(t, more.get(t))
        check((row is not None) == (increment or phase in ("before", "choice") or t in more)
              and (not row or row["selection_request"] == str(t == sel)), f"bad coverage {key}/{t}")
        after = None if read is None else int(t >= read)
        obs = evidence(q, views, row, after)
        turn = turns.get(t, {})
        pads = [c for c in contacts if retained(t, c)] if q["uses_touch"] else []
        present = {int(c["event"]) for c in pads}
        same = previous_pairs & present
        reads = [c for c in contacts if number(c["read_request_t"]) == t]
        withdrawals = [c for c in contacts if number(c["withdrawal_request_t"]) == t]
        prior = prior_status(t, latest, row is not None)
        if prior == "retained":
            check(latest in q["history_source_indices"], "lost frame in valid window")
        command, label, cap = next((a for a in behaviour if a[0] >= t), (None, "", ""))
        result = dict(key=key, queue=e["queue"], scene=e["scene"], seed=e["seed"], mode=e["mode"],
                      t=t, executed=q["executed"], phase=phase,
                      source=(more[t]["source"] if t in more else "increment" if increment else
                              "original" if row else "unannotated"),
                      length=q["length"], mask=int(q["length"] > 0),
                      history_source_indices=joined(q["history_source_indices"]), **obs,
                      uses_touch=int(q["uses_touch"]), after_read=after, read_events=joined(c["event"] for c in reads),
                      matched_in_window=joined(sorted(present)), earlier_hit_pairs=joined(sorted(previous_pairs)),
                      shared_pairs=joined(sorted(same)), same_pair_in_window=int(bool(same)) if previous_pairs else None,
                      first_pair_in_window=int(any(c["event"] == "1" for c in pads)),
                      wrong_pair_in_window=int(any(c["cap"] != TARGET for c in pads)),
                      withdrawal_events=joined(c["event"] for c in withdrawals),
                      turn_event=turn.get("event", ""), turn_command=turn.get("next_motion_t", ""),
                      turn_to=turn.get("next_cap", ""), new_cap=turn.get("reexploration", ""),
                      turn_pair_in_window=int(turn in pads) if turn and q["uses_touch"] else None,
                      choice_command=e["selection_t"] if t == sel else "",
                      choice=e["selection"] if t == sel else "", prior_hit=last_hit, prior_frame=latest,
                      prior_status=prior, next_event=label, next_command=command, next_object=cap,
                      issued_here=int(command < t + q["executed"]) if command is not None else None)
        if with_distances:
            frames = json.loads(row["visible_past"]) if row else []
            distances = json.loads(row["displacement_mm"]) if row else []
            check(len(frames) == len(distances), f"source alignment {key}/{t}")
            result.update(time_s=t / 20, visible_past_s=joined(i / 20 for i in frames),
                          displacement_mm=joined(distances))
        if obs["position"] == "history_only":
            latest = max(obs["latest_visible"], latest if latest is not None else -1)
            last_hit = t
            previous_pairs.update(present)
        yield result


def summarize(e, key, contacts, req):
    by_t = {r["t"]: r for r in req}
    before = [r for r in req if r["phase"] == "before"]
    hits = [r for r in before if r["position"] == "history_only"]
    eligible = sum(r["position"] in ("neither", "history_only") for r in before)
    unknown = sum(r["position"] == "unknown" for r in before)
    if e["selection_request_t"]:
        check([len(before), len(hits), eligible, unknown] == [int(e[k]) for k in
              ("history_before_n", "history_positive", "history_eligible", "history_unknown")],
              f"episode summary mismatch {key}")
    first = contacts[0] if contacts else {}
    turns = [r for r in req if r["turn_event"]]
    chosen = by_t.get(number(e["selection_request_t"]), {})
    turn = turns[0] if turns else {}
    read = by_t.get(number(e["first_fusion_read_t"]), {})
    extra = [r for r in req if r["phase"] == "no_choice" and r["source"] != "unannotated"]
    extra_hits = [r for r in extra if r["position"] == "history_only"]
    return dict(key=key, queue=e["queue"], scene=e["scene"], seed=e["seed"], mode=e["mode"],
                target_slot=e["target_slot"], target_object=TARGET, target_texture="horizontal",
                material="not_measured", texture_from_rgb="not_scored",
                expert_next="not_applicable", first_probe=e["first_probe"], first_touch_tick=e["first_touch_tick"],
                first_image_status=first.get("image_status", "no_probe"),
                first_pad=first.get("touch_frame", ""), first_pad_confirm=first.get("touch_confirm_frame", ""),
                first_read_request=e["first_read_request_t"], policy_read=e["first_fusion_read_t"],
                read_status=("disabled" if e["mode"] == "V" else "matched" if read else
                             "unknown" if contacts else "no_probe"),
                read_position=read.get("position", "na"), first_rejection_request=e["first_rejection_request_t"],
                rejections=e["rejection_num"], turns=len(turns), turn_request=turn.get("t"),
                turn_command=turn.get("turn_command"),
                turn_to=turn.get("turn_to"), turn_position=turn.get("position", "na"),
                turn_prior_status=turn.get("prior_status", "na"), turn_origin_pair=turn.get("turn_pair_in_window"),
                turn_first_pair=turn.get("first_pair_in_window"), turn_same_pair=turn.get("same_pair_in_window"),
                choice_request=chosen.get("t"),
                choice_command=e["selection_t"], choice=e["selection"], choice_clock=e["selection_timing"],
                choice_position=chosen.get("position", "na"), choice_first_pair=chosen.get("first_pair_in_window"),
                choice_same_pair=chosen.get("same_pair_in_window"),
                choice_prior_status=chosen.get("prior_status", "na"), target_lift=e["target_lift_i"],
                success=int(e["success"] == "True"), steps=e["steps"], requests=len(req),
                annotated=sum(r["source"] != "unannotated" for r in req), before_status=e["visibility"],
                no_choice_annotated=len(extra), no_choice_history_only=len(extra_hits) if extra else None,
                no_choice_hit_requests=joined(r["t"] for r in extra_hits),
                before=len(before), eligible=eligible, unknown=unknown, history_only=len(hits),
                at_or_after_read=sum(r["after_read"] == 1 for r in hits),
                first_pair=sum(r["first_pair_in_window"] for r in hits),
                any_pair=sum(bool(r["matched_in_window"]) for r in hits),
                wrong_pair=sum(r["wrong_pair_in_window"] for r in hits),
                hit_requests=joined(r["t"] for r in hits))
