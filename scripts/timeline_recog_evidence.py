"""Export candidate-independent physical, request and binocular evidence for the master audit."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from timeline_recog_blind import verified_numeric
from timeline_recog_clock import nominal_rows, tick
from timeline_recog_events import SIDES, at, first, min_known, spans
from timeline_recog_inputs import (
    BASE, CAMERAS, CAPS, METHOD_SHA, PROTOCOL_SHA, atomic, check, json_at,
    read_csv, require_cpu, sha, write_csv, write_json,
)
from timeline_recog_pixels import CUES, POSITION, binocular, classify_frame, load_clip


def key(info):
    return dict(split=info["split"], episode=info["episode"])


def view_rows(event, frame, scores, source_s):
    cues = event["primary_cues"].split("|")
    for view in CAMERAS:
        for cue in CUES:
            state, raw, small, reason, native_box, policy_box = scores[view][cue]
            yield dict(**key(event), event_id=event["event_id"], frame=frame, view=view, cue=cue,
                       visible=state, raw_visible=raw, confidence="unknown" if state == -1 else "high",
                       reason=reason, primary_cue=int(cue in cues), source_s=source_s,
                       policy_only=small, relative_s=frame/20,
                       raw_support=describe(native_box), policy_support=describe(policy_box))


def describe(measure):
    if measure is None:
        return ""
    if isinstance(measure, tuple):
        return "|".join(str(round(k, 2)) for k in measure)
    return str(measure)


def displacement(event, fk, z):
    """Do not project an unmeasured moving object back to its initial spot."""
    if "objects" in z or not event["slot"]:
        return None
    start = (event["first_touch_tick"]+4)//5
    j = CAPS.index(event["cap"])
    load = np.any(z["gel"][:, :, :, j] != 0, axis=(1, 2, 3))
    moved = np.linalg.norm(fk["actual"]-fk["actual"][start], axis=-1) > 5
    return first((load & moved)[start:event["stop"]], offset=start)


def annotate(event, fk, z, out, vis, intervals):
    clip = load_clip(out, event)
    moved = displacement(event, fk, z)
    t = event["t"]
    primary = set(event["primary_cues"].split("|"))-{""}
    start, stop = event["start"], event["stop"]
    timelines = {(view, cue): [] for view in (*CAMERAS, "either") for cue in CUES}
    for i, frame in enumerate(range(start, stop)):
        images = {k: v[i] for k, v in clip.items()} if clip else {}
        displaced = [int(event["slot"][1:])] if moved is not None and frame >= moved else []
        scores = classify_frame(fk, frame, images, displaced)
        vis.writerows(view_rows(event, frame, scores, round(float(z["clock"][frame, -1]), 9)))
        for cue in CUES:
            values = []
            for view in CAMERAS:
                state = scores[view][cue][0]
                timelines[view, cue].append(state)
                values.append(state)
            timelines["either", cue].append(binocular(*values))
    for (view, cue), values in timelines.items():
        for state in (1, 0, -1):
            for a, b in spans(np.asarray(values) == state):
                intervals.append(dict(**key(event), event_id=event["event_id"], view=view, cue=cue,
                                      primary_cue=int(cue in primary), visible=state,
                                      start=a+start, stop=b+start, first_frame=a+start,
                                      last_frame=b+start-1, first_s=at(a+start), last_s=at(b+start-1)))
    event["displacement_uncertain_from"] = moved
    event["cue_reliable"] = -1
    if t is None or not primary:
        return
    states = {k: timelines["either", k][t-start] for k in sorted(primary)}
    if -1 in states.values():
        event["missing_reason"] = "|".join(filter(None, [event["missing_reason"], "uncertain_current_cue"]))
    else:
        event["cue_reliable"] = 1
    event["current_joint"] = json.dumps(states, separators=(",", ":"))
    event["current_any_alternative"] = (max(states.values()) if 1 in states.values() else
                                        (-1 if -1 in states.values() else 0)) if event["role"] == "unprobed_alternatives" else None
    event["current_all_slots_cross_view"] = int(all(timelines["either", k][t-start] == 1 for k in POSITION))
    event["current_all_slots_one_view"] = int(timelines["either", "layout"][t-start] == 1)
    event["unknown_primary_history_frames"] = sum(
        any(timelines["either", k][f-start] == -1 for k in primary) for f in range(max(0, t-31), t))


def summarize_numeric(event, z, fk, approaches):
    n = len(z["raw"])
    j = CAPS.index(event["cap"])
    slot = int(event["slot"][1]) if event["slot"] else None
    frame = (event["first_touch_tick"]+4)//5
    end = min(len(z["q"]), (event["last_touch_tick"]+4)//5+1)
    side = z["gel"][:, :, :, j, :]
    held = np.any(side != 0, axis=(1, 2, 3))
    rise = fk["actual"][:, 2]-fk["actual"][frame, 2]
    lifted = first((held & (rise >= 15))[frame:end], 3, frame)
    event["loaded_tcp_lift_proxy_s"] = at(lifted)
    event["lift_proxy_confirm_s"] = at(lifted+2) if lifted is not None else None
    event["approach_camera_independent"] = int("objects" in z)
    event["actual_cap_approach_s"] = at(approaches["actual"][slot]) if slot is not None else None
    event["sent_cap_approach_s"] = at(approaches["sent"][slot]) if slot is not None else None
    event["approach_request_t"] = (int(round(event["raw_approach_s"]*20))//4*4
                                   if event["raw_approach_s"] is not None else None)
    event["physical_action_class"] = (
        "target_loaded_lift_proxy" if j == 1 and lifted is not None else
        "target_not_confirmed_lift" if j == 1 else
        "other_loaded_lift_proxy" if lifted is not None else
        "other_then_different_probe" if event["next_distinct_cap"] is not None else
        "other_no_reselection_observed")
    event["release_near_bowl_proxy_s"] = None
    if lifted is not None and "roots" in fk and j == 1:
        bowl_xy = (z["destination"][:, :2]*1000 if "destination" in z
                   else fk["roots"][:, 0, :2]+[-10, -190])
        near = np.linalg.norm(fk["actual"][:, :2]-bowl_xy, axis=1) <= 18
        open_jaw = z["q"][:, 7:].sum(1) > .04
        free = ~np.any((side != 0) | (z["case"][:, :, :, j, :] != 0), axis=(1, 2, 3))
        event["release_near_bowl_proxy_s"] = at(first((near & open_jaw & free)[lifted:], 3, lifted))
    event["clip_history_complete"] = int(event["t"] is not None and event["start"] <= max(0, event["t"]-31)
                                         and event["stop"] > event["t"] and bool(event["blind_id"]))
    event["source_state_count"] = len(z["q"])
    event["pre_action_count"] = n


def requests(info, z, events):
    n = info["n_frames"]
    dev = info["split"] == "dev"
    for t in range(0, n if dev else n-15, 4):
        eligible = [r["event_id"] for r in events if r["t"] is not None and
                    r["last_adjustable_t"] is not None and r["t"] <= t <= r["last_adjustable_t"]
                    and r["touch_frame"] >= t-31]
        yield dict(**key(info), t=t, prefix_stop=min(t+4, n),
                   source_s=round(float(z["clock"][t, -1]), 9),
                   kind="recorded_prefix" if dev else "offline_projection",
                   relative_s=t/20, history_start=max(0, t-31), touch_pad=max(0, 31-t),
                   observation_t=t, horizon_stop=t+16, counter=int(z["sim_step"][t]) if dev else None,
                   request_index=t//4, worker_row=info["worker_start"]+t//4 if dev else None,
                   worker_roundtrip_ms=info["worker_ms"][t//4] if dev else None,
                   packet_verified="prefix_and_count" if dev else "not_a_policy_request",
                   tactile_path=int(info["policy"] != "vision") if dev else None,
                   fresh_adjustable_events="|".join(eligible))


def actions(info, z, fk):
    dev = info["split"] == "dev"
    for t in range(info["n_frames"]):
        row = dict(**key(info), frame=t, source_s=round(float(z["clock"][t, -1]), 9),
                   request_t=t//4*4 if dev or t//4*4+15 < info["n_frames"] else None, slot=t % 4,
                   arm_source="executed" if dev else "expert",
                   raw_grip=float(z["raw"][t, 7]), sent_grip=float(z["sent"][t, 7]),
                   actual_opening_mm=float(z["q"][t, 7:].sum()*1000),
                   teacher_phase=int(z["phase"][t]) if not dev else None,
                   teacher_slot=int(z["slot"][t]) if not dev else None,
                   teacher_match=int(z["post_contact_match"][t]) if not dev else None)
        for kind in ("raw", "sent", "actual"):
            for axis, num in zip("xyz", fk[kind][t]):
                row[f"{kind}_{axis}_mm"] = round(float(num), 5)
        yield row


def tactile_rows(info, z, s):
    gel = np.linalg.norm(z["gel"], axis=-1)
    case = np.linalg.norm(z["case"], axis=-1)
    for t, clock in enumerate(z["clock"]):
        row = dict(**key(info), frame=t, pre_action=int(t < info["n_frames"]),
                   force_start_s=round(float(clock[0]), 9), source_s=round(float(clock[-1]), 9),
                   first_tick=t*5-4, last_tick=t*5, relative_s=t/20,
                   force_clock=info["clock_kind"], image_reference_ok=int(s["valid"]) if s else None)
        for j, side in enumerate(SIDES):
            for c, name in enumerate(CAPS):
                row[f"{side}_{name}_gel_N"] = round(float(gel[t, :, j, c].max()), 7)
                row[f"{side}_{name}_case_N"] = round(float(case[t, :, j, c].max()), 7)
            valid = s is not None and t < info["n_frames"]
            for k in ("mae", "count", "on", "changed"):
                row[f"{side}_{k}"] = (round(float(s[k][t, j]), 7) if k == "mae"
                                      else int(s[k][t, j])) if valid else None
            row[side+"_crc32"] = int(z["pad_crc32"][t, j]) if valid else None
        yield row


def inventory(info, series, fk):
    dev = info["split"] == "dev"
    row = dict(**key(info), scene=info["scene"], policy=info["policy"], n_frames=info["n_frames"],
               has_rgb=info["has_rgb"], has_touch=info["has_touch"], has_force=info["has_force"],
               events=len(info["events"]), source=info["source"], sha256=info["sha256"],
               numeric="numeric/"+info["episode"].replace("/", "_")+".npz",
               numeric_sha256=info["numeric_sha256"], fps=20, force_hz=100, action_offset=0,
               pre_action=True, clock=info["clock_kind"], source_frame0_s=info["origin_s"],
               timestamp_limit="no_separate_camera_or_pad_PTS",
               source_format=info["stream_format"], decoded_rgb_pairs=info.get("decoded_rgb_pairs", 0),
               views="agentview|wristview", pads="gsmini_left|gsmini_right", filters="|".join(CAPS),
               dimensions="state9|command8|rgb448x448x3|pads240x320x3",
               has_object_pose=int(dev), has_filter_identity=1, has_search_labels=int(not dev),
               rgb_zip_sha256=info.get("zip_sha256"), trace_sha256=info.get("trace_sha256"),
               worker_sha256=info.get("worker_sha256"), fk_error_um=fk["fk_um"],
               registration_error_mm=fk["reg_error_mm"], registration_valid=fk["reg_valid"],
               reset_pose_error_mm=fk.get("reproj_max_mm"), sensor_reference_ok=int(series["valid"]) if series else None,
               missing_reason="" if info["has_rgb"] else "no_rgb_zip_or_native_sensor_records",
               archive_files="|".join(info.get("directory", [])))
    return row


def raw_check(info, events, prior):
    first_event = events[0]
    bilateral = min_known(*(r["bilateral_tick"] for r in events))
    values = dict(raw_approach_s=int(round(first_event["raw_approach_s"]*100)),
                  first_touch_s=first_event["first_touch_tick"], bilateral_gel_s=bilateral,
                  first_lift_s=None if first_event["first_lift_s"] is None else int(round(first_event["first_lift_s"]*100)))
    for k, number in values.items():
        expected = tick(prior[k]) if prior[k] else None
        check(number == expected, (info["episode"], k, number, expected))
    check(first_event["cap"] == prior["first_touched"] and int(prior["contact_n"]) == len(events)
          and first_event["first_lifted"] == (prior["first_lifted"] or None), "object identity")


def stream_writer(stack, file, sample):
    f = stack.enter_context(atomic(file))
    writer = csv.DictWriter(f, fieldnames=list(sample), lineterminator="\n")
    writer.writeheader()
    return writer


def export(root, run, out, dest):
    prior = {(r["policy"], int(r["scene"])): r for r in nominal_rows(root)}
    maps = {r["event_id"]: r for r in read_csv(out/"event_map.csv")}
    all_events, all_requests, all_inventory, intervals = [], [], [], []
    vis = pads = motion = initial = None
    with ExitStack() as stack:
        for count, (info, z, fk, events, series, approaches) in enumerate(verified_numeric(root, run, out), 1):
            if info["split"] == "dev":
                raw_check(info, events, prior[info["policy"], info["scene"]])
            all_inventory.append(inventory(info, series, fk))
            all_requests.extend(requests(info, z, events))
            if not pads:
                pads = stream_writer(stack, dest/"tactile.csv", next(tactile_rows(info, z, series)))
                motion = stream_writer(stack, dest/"actions.csv", next(actions(info, z, fk)))
            pads.writerows(tactile_rows(info, z, series))
            motion.writerows(actions(info, z, fk))
            images = {k: z[k+"_initial"] for k in CAMERAS} if info["has_rgb"] else {}
            scores = classify_frame(fk, 0, images, [])
            init = dict(**key(info), event_id="", primary_cues="")
            init_rows = list(view_rows(init, 0, scores, info["origin_s"]))
            if not vis:
                vis = stream_writer(stack, dest/"visibility.csv", init_rows[0])
                initial = stream_writer(stack, dest/"initial_visibility.csv", init_rows[0])
            initial.writerows(init_rows)
            for event in events:
                match = maps.pop(event["event_id"])
                check(all(str(event[k] if event[k] is not None else "") == v for k, v in match.items()),
                      "blind mapping drift")
                summarize_numeric(event, z, fk, approaches)
                annotate(event, fk, z, out, vis, intervals)
                all_events.append(event)
            if count % 10 == 0:
                print("analyzed", count, len(all_events), flush=True)
        check(not maps and len(all_inventory) == 110, "denominator")
    write_csv(dest/"events.csv", all_events)
    write_csv(dest/"requests.csv", all_requests)
    write_csv(dest/"inventory.csv", all_inventory)
    write_csv(dest/"intervals.csv", intervals)
    paths = ("events", "requests", "inventory", "intervals", "initial_visibility", "visibility", "actions", "tactile")
    sizes = {}
    for split in ("train", "val", "dev"):
        rows = [r for r in all_events if r["split"] == split]
        primary = [r for r in rows if r["primary"]]
        sizes[split] = dict(episodes=len(primary), events=len(rows), primary_readable=sum(
            r["first_read_t"] is not None for r in primary),
            primary_adjustable=sum(r["adjustable"] == 1 for r in primary),
            primary_current_reliable=sum(r["cue_reliable"] == 1 and r["adjustable"] == 1 for r in primary),
            clocks=sum(r["split"] == split for r in all_requests))
    write_json(dest/"READY_evidence.json", dict(
        stage="evidence", role="A", base=BASE, protocol_sha256=PROTOCOL_SHA, method_sha256=METHOD_SHA,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        denominators=sizes, files={k+".csv":sha(dest/(k+".csv")) for k in paths},
        checks={"nominal_raw_vs_table":20, "event_map":len(all_events)},
        gaps=["Expert pose inferred at reset. Object lift/placement unavailable as physical truth.",
              "Camera and pad frames are aligned by control index without independent packet timestamps.",
              "Use the eligibility and path flags. Unknown camera or tactile inputs are not negative votes."]))
    print(sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="collected data root")
    parser.add_argument("--dest", type=Path, help="new evidence directory, defaults to --out")
    args = parser.parse_args()
    require_cpu()
    run, out = args.run.resolve(), args.out.resolve()
    dest = args.dest.resolve() if args.dest else out
    check(out.is_relative_to(run/"recog") and dest.is_relative_to(run/"recog"), "output")
    check(not (dest/"READY_evidence.json").exists(), "already done")
    export(Path(os.environ["CASR_EVIDENCE_REPO"]), run, out, dest)


if __name__ == "__main__":
    main()
