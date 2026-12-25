"""Audit clocks, ordering and continuous opportunity without scoring a candidate."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.timeline_fr3_archive import Archive, grid, load, require, rows, save_json, sha, table
from scripts.timeline_fr3_events import verified
from scripts.timeline_fr3_labels import DIMENSIONS
from scripts.timeline_fr3_timing import compact, describe


def entry_rows(a):
    labels = rows(a.out / "entry_annotations.csv")
    by_ep = {r["episode"]: r for r in labels}
    require(len(labels) == len(by_ep) and by_ep.keys() == a.allowed.keys(), "missing or repeated entry")
    result = []
    for row in a.all_rows:
        ep = row["episode"]
        item = dict(split=row["split"], episode=ep, start=row["start"], reason=row["reason"],
                    front_bulb_and_shaft="", high_bulb_between_jaws="", held_context="unknown",
                    first_contact_observed="unknown", source_timestamp="", panel_sha256="")
        if ep in by_ep:
            ann = by_ep[ep]
            d = verified(a, ep)
            require(ann["split"] == row["split"] and ann["frame"] == row["start"]
                    and ann["panel_sha256"] == sha(a.out / "cache/review" / (ep + ".png")), "wrong entry")
            for key in ("front_bulb_and_shaft", "high_bulb_between_jaws", "panel_sha256"):
                item[key] = ann[key]
            if item["front_bulb_and_shaft"] == item["high_bulb_between_jaws"] == "1":
                item["held_context"] = "supported"
            item["source_timestamp"] = float(d["source_timestamp"][0])
            item["first_contact_observed"] = "outside_segment"
        result.append(item)
    return result


def transit_rows(a, events):
    sources = rows(a.out / "transit_annotations.csv")
    ann = {d["event_id"]: d for d in sources}
    require(len(sources) == len(ann), "duplicate transit annotations")
    output = []
    for e in events:
        if e["phase"] != "transit":
            continue
        rec = ann.pop(e["event_id"])
        require(not e["cue"] and e["qualified"] == "0" and e["task_relevance"] == "unknown",
                "transit proxy promoted")
        require((e["tag"], e["confirm"]) == (rec["tag"], rec["confirm"])
                and rec["context_sha256"] == sha(a.out / "cache/context" / (rec["tag"] + ".png")),
                "wrong transit context")
        fields = ("split", "episode", "event_id", "tag", "order", "prev_event", "next_event", "event_type",
                  "onset", "confirm", "t", "confirm_s", "confirm_from_withdrawal_s", "over_gauze",
                  "from_gauze_frames", "from_gauze_s", "to_release_s", "phase", "phase_at_t",
                  "x_m", "y_m", "z_m", "qualified", "task_relevance")
        output.append(dict(**{k: e[k] for k in fields}, x_offset_mm=(float(e["x_m"])-.58)*1000,
                           review_note=rec["note"], context_sha256=rec["context_sha256"]))
    require(not ann, "unexpected transit annotation")
    return output


def observability(e, decisions, offsets):
    """Absolute decision lists. The same decision may contain more than one event."""
    reference, onset, confirm = map(int, (e["reference"], e["onset"], e["confirm"]))
    t = int(e["t"]) if e["t"] else None
    full = [k for k in decisions if k-31 <= reference and confirm <= k]
    require(t == next((k for k in decisions if k >= confirm), None), "incorrect first decision")
    require((e["readable"] == "1") == bool(full) and (not full or full[0] == t),
            "incorrect reference lifetime")
    strict = int(e["strict_confirm"]) if e["strict_confirm"] else None
    if strict is not None:
        require(confirm <= strict < int(e["change_stop"]), "strict confirmation outside burst")
    result = {k: e[k] for k in ("split", "episode", "event_id", "primary", "qualified", "event_type",
                                "phase", "reference", "onset", "confirm", "t", "readable", "adjustable",
                                "adjustable_until", "next_command", "strict_confirm", "strict_t", "reason")}
    result.update(complete_input_t=compact(full), complete_input_count=len(full),
                  strict_readable_at_same_t=int(bool(full) and strict is not None and strict <= t))
    for label, i in (("onset", onset), ("confirm", confirm)):
        result[label + "_in_touch_t"] = compact(k for k in decisions if k-31 <= i <= k)
        result[label + "_in_l4_t"] = compact(k for k in decisions if i-k in offsets)
        result[label + "_in_target_t"] = compact(k for k in decisions if k < i <= k+16)
    return result


def opportunity(e, level):
    """Mutually exclusive states for a continuous 32-row inspection."""
    require(e["qualified"] == "1", "ineligible event")
    if e["task_relevance"] != "supported":
        return "role_unknown"
    now, past = e[level+"_now"], e[level+"_history"]
    if now == "1":
        return "present_now"
    if now == "?":
        return "current_unknown"
    require(now == "0" and past in ("1", "0", "?"), "bad current/history status")
    return {"1": "history_only", "0": "confirmed_absent_throughout", "?": "history_unknown"}[past]


def count(series):
    return dict(Counter(series))


def opportunity_stats(sub, level):
    decisions = [opportunity(e, level) for e in sub]
    supported = [e for e in sub if e["task_relevance"] == "supported"]
    check = [e for e in supported if e[level+"_now"] == "0" and e[level+"_history"] == "1"]
    categories = ("present_now", "history_only", "confirmed_absent_throughout", "role_unknown",
                  "current_unknown", "history_unknown")
    return dict(n=len(sub), continuous={k: decisions.count(k) for k in categories},
                decidable=sum(k in ("present_now", "confirmed_absent_throughout", "history_only")
                              for k in decisions),
                before_onset_if_history_only=count(e[level+"_before_onset"] for e in check),
                supported_before_onset=count(e[level+"_before_onset"] for e in supported),
                supported_before_reference=count(e[level+"_before_reference"] for e in supported),
                supported_raw_now=count(e[level+"_now_raw"] for e in supported),
                supported_front_high_now=count(e[level+"_front"] + e[level+"_high"] for e in supported))


def cohort(events, obs):
    projected = {e["event_id"]: e for e in obs}
    visibility = {k: opportunity_stats(events, k) for k in DIMENSIONS}
    return dict(events=len(events), trajectories=len({e["episode"] for e in events}),
                strict_ever=sum(bool(e["strict_confirm"]) for e in events),
                strict_at_same_t=sum(projected[e["event_id"]]["strict_readable_at_same_t"] for e in events),
                role=count(e["task_relevance"] for e in events),
                direction=count(e["direction_pair"] for e in events),
                confirm_minus_onset_s=describe([float(e["confirm_s"])-float(e["onset_s"]) for e in events]),
                t_minus_confirm_s=describe([float(e["t_s"])-float(e["confirm_s"]) for e in events]),
                last_minus_t_s=describe([float(e["adjustable_until_s"])-float(e["t_s"]) for e in events]),
                next_minus_t_s=describe([float(e["next_command_s"])-float(e["t_s"]) for e in events]),
                **visibility)


def flow(sub):
    legal = [e for e in sub if e["start"]]
    changes = [e for e in legal if e["confirm"]]
    assigned = [e for e in changes if e["cue"]]
    directed = [e for e in assigned if e["event_type"] in ("squeeze", "loosen")]
    readable = [e for e in directed if e["readable"] == "1"]
    remaining = [e for e in readable if e["adjustable"] == "1"]
    require(remaining == [e for e in sub if e["qualified"] == "1"], "qualification changed")
    primary = [e for e in remaining if e["primary"] == "1"]
    require(len(primary) == len({e["episode"] for e in remaining}), "lost primary")
    supported = [e for e in primary if e["task_relevance"] == "supported"]
    stages = dict(all_trajectory_rows=sub, legal_segment_rows=legal, confirmed=changes,
                  assigned_before_release=assigned, directed=directed, readable=readable,
                  adjustable=remaining, primary=primary, supported_primary=supported)
    return {name: dict(trajectories=len({e["episode"] for e in group}), records=len(group))
            for name, group in stages.items()}


def counts(events, obs, entry, transit, bursts):
    q = [e for e in events if e["qualified"] == "1"]
    main = [e for e in q if e["primary"] == "1"]
    require(len(obs) == sum(bool(e["confirm"]) for e in events), "missing change")
    return dict(flow=flow(events), entry=count(r["held_context"] for r in entry),
                burst_side=count(b["side"] for b in bursts),
                bilateral=count(b["reason"] for b in bursts if b["side"] == "bilateral"),
                confirmed_direction=count(r["event_type"] for r in obs),
                confirmed_exclusions_and_qualified=count(r["reason"] for r in obs),
                transit_flags=count(r["review_note"] for r in transit),
                complete_input_events=sum(bool(r["complete_input_count"]) for r in obs),
                complete_input_pairs=sum(r["complete_input_count"] for r in obs),
                complete_input_windows=len({(r["episode"], k) for r in obs
                                            for k in json.loads(r["complete_input_t"])}),
                no_legal_t=sum(not r["t"] for r in obs),
                reference_outside=sum(bool(r["t"]) and r["readable"] != "1" for r in obs),
                strict_ever=sum(bool(r["strict_confirm"]) for r in obs),
                strict_same=sum(r["strict_readable_at_same_t"] for r in obs),
                primary=cohort(main, obs), all_qualified=cohort(q, obs))


def calculate(a):
    for stage, filename in (("visibility", "events.csv"), ("events", "bursts.csv")):
        seal = json.loads(load(a.out / f"READY_{stage}.json"))
        require(sha(a.out / filename) == seal["artifacts"][filename], "changed " + filename)
    events, bursts = (rows(a.out / name) for name in ("events.csv", "bursts.csv"))
    entry = entry_rows(a)
    transit = transit_rows(a, events)
    obs = []
    for e in events:
        if e["confirm"]:
            r = a.allowed[e["episode"]]
            obs.append(observability(e, grid(r["start"], r["stop"]), a.configs["L4"]["offsets"]))
    summary = {}
    for split in ("train", "val"):
        summary[split] = counts(*([e for e in data if e["split"] == split]
                                  for data in (events, obs, entry, transit, bursts)))
    return {"entry.csv": entry, "transit_review.csv": transit, "observability.csv": obs}, summary


def main(a):
    tables, summary = calculate(a)
    names = ["entry_annotations.csv", "transit_annotations.csv", "continuous_summary.json"]
    for name, data in tables.items():
        table(a.out / name, data)
        names.append(name)
    save_json(a.out / "continuous_summary.json", summary)
    a.receipt("summary", [a.out / f for f in names], {k: s["flow"] for k, s in summary.items()}, [
        "The entry context cannot identify the initial pickup or certify a grasp.",
        "Supplementary transit flags do not reassign phases or change any frozen event.",
        "Strict sensitivity requires three distinct images per pad by the original decision. No t reselection.",
        "Continuous opportunities are image review outcomes. Configuration scoring and blind review are separate."
    ])
    for k, s in summary.items():
        print(k, s["flow"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(Archive(parser.parse_args().out))
