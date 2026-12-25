"""Post-label audit of object identity, within-probe actions and train-only surface detail.

This is a read-only consumer of the original event and visibility tables. Neither
the outcome records nor the contact-label check can change a visual decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import subprocess

import numpy as np

from ovtm_audit_signals import rotation
from timeline_recog_blind import verified_numeric
from timeline_recog_clock import nominal_rows, tick
from timeline_recog_events import first, min_known
from timeline_recog_inputs import (
    BASE, CAMERAS, CAPS, METHOD_SHA, PROTOCOL_SHA, check, check_hash, episode_lock, json_at,
    read_csv, require_cpu, sha, write_csv, write_json,
)


def lift_masks(objects, tcp, load):
    """Test the root criterion and separately bound the bottom of an oriented box.

    Nominal local bounds are [-21.5,21.5] mm in XY and [0,24] mm in Z.
    A stricter support test guards against confusing a tilted cap with a lift.
    The absolute reference is the initial root plane. No mesh data are required.
    """
    xyz = objects[:, :3].astype(float)*1000
    axis = rotation(objects[:, 3:7]).as_matrix()[:, 2]
    height = xyz[:, 2]-xyz[0, 2]
    lower = height+12*axis[:, 2]-np.abs(axis) @ [21.5, 21.5, 12.]
    held = (np.linalg.norm(xyz-tcp, axis=1) <= 60) & load
    return held & (height >= 15), held & (lower >= 15)


def bounded_first(mask, start, stop, dwell=3):
    """Do not borrow future samples to pass dwell across the next probe."""
    return first(mask[start:stop], dwell, start)


def frame_number(s, start, stop):
    if s in (None, ""):
        return None
    i = round(float(s)*20)
    return i if start <= i < stop else None


def link_trajectory(root, run, info, prior):
    """The historical CSV hashes its derivative NPZ, trace.json hashes the raw NPZ."""
    check(info["split"] == "dev" and prior["group"] == "nominal" and
          prior["task"] == "recog/07" and info["policy"] == prior["policy"] and
          info["scene"] == int(prior["scene"]), "nominal keys")
    source = root/info["source"]
    path = (root/"runs/isaac_visual_diagnosis/recog_07"/f'seed_{info["scene"]}'/
            info["policy"]/"trajectory.npz")
    check(path.resolve() == path and source.resolve() == source, "trajectory link")
    with episode_lock(run):
        meta = json_at(path.with_name("metrics.json"))
        check(meta["trajectory_sha256"] == prior["trajectory_sha256"] and
              root/meta["source"] == source.parent and meta["trace_sha256"] == info["trace_sha256"],
              "derived trajectory provenance")
        check_hash(path, prior["trajectory_sha256"])
        check_hash(source, info["sha256"])
        check_hash(source.with_name("trace.json"), meta["trace_sha256"])
        with np.load(path, allow_pickle=False) as derived, np.load(source, allow_pickle=False) as raw:
            for name in raw.files:
                np.testing.assert_array_equal(raw[name], derived[name])
            count = len(raw.files)
    return dict(episode=info["episode"], source=info["source"], source_sha256=info["sha256"],
                trace_sha256=info["trace_sha256"], historical_trajectory=str(path.relative_to(root)),
                historical_sha256=prior["trajectory_sha256"], identical_raw_arrays=count)


def validate_dev(info, events, fk, prior):
    """Check identities before and after switches as well as all native goal times."""
    r = events[0]
    identity = CAPS[fk["by_slot"][int(r["raw_approach_slot"][1:])]]
    check(identity == prior["raw_approach_cap"], "first approach identity")
    check(prior["first_touched"] == r["cap"], "first contact identity")
    target = [e for e in events if e["cap"] == CAPS[1]]
    values = dict(last_touch_s=max(e["last_touch_tick"] for e in events),
                  target_touch_s=min_known(*(e["first_touch_tick"] for e in target)),
                  target_bilateral_s=min_known(*(e["bilateral_tick"] for e in target)))
    for field, source in (("goal_geometry_s", "placement_geometry_s"),
                          ("goal_release_s", "placement_release_s"), ("stable_s", "stable_s")):
        values[field] = round(100*r[source]) if r[source] is not None else None
    for field, value in values.items():
        check(value == (tick(prior[field]) if prior[field] else None),
              (info["episode"], field, value, prior[field]))


def image_identity(z, series):
    """First two-frame pad run, linked only to nearby physical load on the same pad."""
    if series is None or not series["valid"]:
        return None, (), "missing_or_unstable"
    runs = [(u, j) for j, side in enumerate(series["runs"]) for u, _ in side]
    if not runs:
        return None, (), "no_pair"
    u = min(k for k, _ in runs)
    sides = [j for k, j in runs if k == u]
    gel = z["gel"][max(1, u-1):u+2][:, :, sides]
    indices = np.flatnonzero(np.any(gel != 0, axis=(0, 1, 2, 4)))
    names = tuple(CAPS[j] for j in indices)
    return u, names, "same_pad_load" if len(names) == 1 else "ambiguous_or_no_load"


def local_actions(info, z, fk, events, series, records, paths):
    dev = info["split"] == "dev"
    u, names, attribution = image_identity(z, series)
    candidate = names[0] if len(names) == 1 else None
    all_loads = np.any((z["gel"] != 0) | (z["case"] != 0), axis=(1, 2, 4))
    all_loads[0] = False
    masks = [lift_masks(z["objects"][:, j], fk["actual"], all_loads[:, j])
             for j in range(3)] if dev else []
    for i, e in enumerate(events):
        eid, cap = e["event_id"], e["cap"]
        saved, path = records[eid], paths[eid]
        check(saved["cap"] == cap == path["cap"] and saved["slot"] == path["slot"] == e["slot"],
              "changed contact identity")
        start = (e["first_touch_tick"]+4)//5
        following = events[i+1] if i+1 < len(events) else None
        stop = (following["first_touch_tick"]+4)//5 if following else len(z["q"])
        check(0 <= start < stop <= len(z["q"]), "overlapping probes")
        j = CAPS.index(cap)
        lift = bound = None
        if dev:
            lift, bound = (bounded_first(m, start, stop) for m in masks[j])
        height = fk["actual"][:, 2]-fk["actual"][start, 2]
        opening = z["raw"][:, 7] > 0
        # Observation i+1 follows command i. A last expert command lacks a following state.
        withdraw = np.r_[False, opening[:len(height)-1]] & (height >= 15)
        withdrawn = bounded_first(withdraw, start, stop, dwell=1)
        switch = next((q for q in events[i+1:] if q["cap"] != cap), None)
        probe = paths[switch["event_id"]] if switch else None
        next_approach = int(probe["same_cap_approach_frame"]) if probe and probe["same_cap_approach_frame"] else None
        yield dict(split=e["split"], episode=e["episode"], event_id=eid,
                   event_order=i+1, primary=e["primary"], cap=cap, slot=e["slot"],
                   first_touch_tick=e["first_touch_tick"], last_touch_tick=e["last_touch_tick"],
                   first_physical_cap=events[0]["cap"], first_approach_slot=e["raw_approach_slot"],
                   approach_same_slot=int(e["raw_approach_slot"] == e["slot"]),
                   first_episode_pair=u, first_episode_pair_loads="|".join(names),
                   pair_association=attribution,
                   pair_matches_first_force_cap=int(candidate == events[0]["cap"]) if candidate else -1,
                   start=start, stop=stop, same_cap_approach_frame=path["same_cap_approach_frame"],
                   first_open_command=e["open_frame"], first_departure_command=e["raw_departure_frame"],
                   first_observed_open_withdrawal=withdrawn,
                   withdrawal_source_t=(withdrawn-1)//4*4 if withdrawn is not None else None,
                   next_probe=following["event_id"] if following else None,
                   next_same_cap=int(following["cap"] == cap) if following else None,
                   next_distinct_event=switch["event_id"] if switch else None,
                   next_distinct_approach=next_approach,
                   next_distinct_request=next_approach//4*4 if next_approach is not None else None,
                   next_distinct_tick=e["reselection_tick"],
                   tcp_lift_proxy=frame_number(saved["loaded_tcp_lift_proxy_s"], start, stop),
                   release_near_bowl_proxy=frame_number(saved["release_near_bowl_proxy_s"], start, stop),
                   has_object_pose=int(dev), loaded_root15=lift, loaded_box_bottom15=bound,
                   goal_geometry=frame_number(e["placement_geometry_s"], start, stop),
                   goal_release=frame_number(e["placement_release_s"], start, stop),
                   goal_stable=frame_number(e["stable_s"], start, stop))


def train_detail(records, bounds):
    """Tabulate ridge evidence against independently known loaded-cap identity after freeze."""
    grouped = defaultdict(Counter)
    for r in bounds:
        if r["split"] != "train":
            continue
        e = records[r["event_id"]]
        if r["cue"] != "surface_"+e["slot"]:
            continue
        check(r["primary_cue"] == "0" and r["view"] in CAMERAS, "surface role")
        for field in ("seen_frame0", "current"):
            grouped[r["view"], field, e["cap"]][int(r[field])] += 1
    for (view, anchor, cap), counts in sorted(grouped.items()):
        yield dict(split="train", view=view, anchor=anchor, force_identity=cap, n=sum(counts.values()),
                   ridge_detail=counts[1], no_cap_support=counts[0], unresolved=counts[-1],
                   exact_surface_class_unknown=sum(counts.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"])
    run, out = args.run.resolve(), args.out.resolve()
    check(out.is_relative_to(run/"recog") and not (out/"READY_audit.json").exists(), "output")
    checks = json_at(out/"checks/checks.json")
    check(checks["passed"] and checks["method_sha256"] == METHOD_SHA, "prior checks")
    for stage, digest in checks["stage_receipts"].items():
        receipt = out/f"READY_{stage}.json"
        check_hash(receipt, digest)
        for path, expected in json_at(receipt)["files"].items():
            check_hash(out/path, expected)
    records = {r["event_id"]: r for r in read_csv(out/"events.csv")}
    paths = {r["event_id"]: r for r in read_csv(out/"sensor_paths.csv")}
    prior = {(r["policy"], int(r["scene"])): r for r in nominal_rows(root)}
    actions, linkage = [], []
    for info, z, fk, events, series, _ in verified_numeric(root, run, out):
        if info["split"] == "dev":
            ref = prior.pop((info["policy"], info["scene"]))
            linkage.append(link_trajectory(root, run, info, ref))
            validate_dev(info, events, fk, ref)
        actions.extend(local_actions(info, z, fk, events, series, records, paths))
    check(not prior and len(actions) == len(paths) == len(records) == checks["events"] and
          set(paths) == set(records) == {r["event_id"] for r in actions}, "scope")
    detail = list(train_detail(records, read_csv(out/"checks/cue_bounds.csv")))
    check(sum(r["n"] for r in detail) == 4*sum(r["split"] == "train" for r in actions), "train detail")
    write_csv(out/"checks/nominal_sources.csv", linkage)
    write_csv(out/"checks/probe_actions.csv", actions)
    write_csv(out/"checks/surface_train.csv", detail)
    items = ["checks/"+x for x in ("checks.json", "cue_bounds.csv", "probe_actions.csv",
                                           "surface_train.csv", "nominal_sources.csv")]
    ready = dict(role="A", stage="audit", base=BASE, method_sha256=METHOD_SHA, protocol_sha256=PROTOCOL_SHA,
                 git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 files={p: sha(out/p) for p in items},
                 denominators=dict(episodes=checks["episodes"], events=len(actions),
                                   cue_view_events=checks["unique_cue_view_events"], nominal_rechecks=20),
                 gaps=["Event-local action times have no bearing on image evidence or relevance.",
                       "Loaded box-bottom clearance is a conservative nominal geometric bound.",
                       "Surface detail cannot establish an exact three-way surface class."])
    write_json(out/"READY_audit.json", ready)
    print(ready)


if __name__ == "__main__":
    main()
