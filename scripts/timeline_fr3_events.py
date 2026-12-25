"""Apply the training-frozen tactile and adjustment criteria without RGB labels."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from scripts.timeline_fr3_archive import Archive, STREAMS, grid, load, require, sha, table


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, dtype="i1"), 0]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def confirmed(data, a, b, unique=2):
    """First sustained change supported by fresh images of both pads."""
    require(8 <= a < b <= len(data["source_timestamp"]), "change without lag reference")
    seen = [set(), set()]
    time = data["source_timestamp"]
    for i in range(a, b):
        for k, name in enumerate(STREAMS[2:]):
            seen[k].add(data[name][i])
        if i >= a + 2 and min(map(len, seen)) >= unique:
            gaps = np.diff(time[a - 8:i + 1])
            if np.isfinite(gaps).all() and np.all((0 < gaps) & (gaps <= .100)):
                return i, "confirmed"
            return None, "uncertain_clock"
    return None, "too_short" if b - a < 3 else "insufficient_distinct_pad_frames"


def workspace(pose):
    x, y, z = pose[:, :3].T
    valid = (x >= .58) & (z >= .27) & (z <= .48)
    return np.where(valid, np.where(y <= .045, "gauze", "stand"), "transit")


def first_legal(decisions, confirm):
    return next((t for t in decisions if confirm is not None and t >= confirm), None)


def action_evidence(row, d, onset, confirm, decision, phase, sign, zones):
    """Offline outcome annotation only. Future commands never affect input times."""
    start, stop = row["start"], row["stop"]
    release = row["stand_release"] - start
    i = confirm - start
    g = d["action"][:, 7].astype(float)
    last = i
    while last + 1 < release and zones[last + 1] == phase:
        last += 1
    # A command at the release boundary is admissible if still in the same zone.
    if last + 1 == release and zones[release] == phase:
        last += 1
    times = set(grid(start, stop))
    valid, firsts = [], {}
    for k in range(onset - start, min(last, stop - start - 16)):
        if zones[k] != phase:
            continue
        future = g[k + 1:min(k + 17, last + 1)]
        hits = np.flatnonzero(sign * (future - g[k]) >= .015)
        if hits.size:
            valid.append(start + k)
            firsts[start + k] = start + k + 1 + int(hits[0])
    out = dict(adjustable_until=max(valid, default=None),
               last_adjustable_t=max((t for t in valid if t in times), default=None),
               phase_last=start + last, next_command=firsts.get(decision),
               adjustable=int(decision in firsts))
    if decision is not None:
        t = decision - start
        end = min(t + 16, last)
        if end > t:
            dt = np.diff(d["source_timestamp"][t:end + 1])
            if not np.all((dt > 0) & (dt <= .1)):
                out["adjustable"] = "?"
            out["remaining_open_fraction"] = float(np.max(sign * (g[t + 1:end + 1] - g[t])))
            out["arm_max_target_rad"] = float(np.max(np.abs(
                d["action"][t + 1:end + 1, :7] - d["action"][t, :7])))
    return out


def changes(row, d):
    ep, start, stop = row["episode"], row["start"], row["stop"]
    stamp = d["source_timestamp"]
    decisions = grid(start, stop)
    left = d["left"] >= 1
    right = d["right"] >= 1
    zones = workspace(d["pose"])
    events, bursts = [], []
    for side, mask in (("left_only", left & ~right), ("right_only", right & ~left),
                       ("bilateral", left & right)):
        for a, b in runs(mask):
            item = dict(split=row["split"], episode=ep, side=side, onset=start+a, stop=start+b,
                        left_unique=len(set(d["tactile_left"][a:b])),
                        right_unique=len(set(d["tactile_right"][a:b])),
                        left_peak=float(np.max(d["left"][a:b])), right_peak=float(np.max(d["right"][a:b])),
                        reason="unilateral", event_id="")
            bursts.append(item)
            if side != "bilateral":
                continue
            confirm, reason = confirmed(d, a, b)
            item["reason"] = reason
            if confirm is None:
                continue
            third, _ = confirmed(d, a, b, unique=3)
            onset, when = a + start, confirm + start
            t = first_legal(decisions, when)
            reference = onset - 8
            delta = float(d["state"][confirm, 7]) - float(d["state"][a - 8, 7])
            sign = 1 if delta >= .015 else -1 if delta <= -.015 else 0
            direction = {0: "undirected", 1: "loosen", -1: "squeeze"}[sign]
            phase = str(zones[confirm])
            item["event_id"] = f"{ep}_{len(events)+1:03d}"
            readable = t is not None and reference >= t - 31
            in_zone = phase != "transit" and when < row["stand_release"]
            e = dict(split=row["split"], episode=ep, event_id=item["event_id"], event_type=direction,
                     primary=0, cue=phase + "_position" if in_zone else "", onset=onset, confirm=when,
                     t=t, adjustable_until=None, adjustable="?", cue_reliable="?", reason="",
                     qualified=0, reference=reference, change_stop=start+b, phase=phase,
                     measured_delta=delta, onset_s=float(stamp[a]), confirm_s=float(stamp[confirm]),
                     t_s=None if t is None else float(stamp[t-start]), readable=int(readable),
                     delay_frames=None if t is None else t-when,
                     strict_confirm=None if third is None else third + start,
                     strict_t=first_legal(decisions, None if third is None else third + start))
            if sign and in_zone:
                e.update(action_evidence(row, d, onset, when, t, phase, sign, zones))
            if not in_zone:
                e["reason"] = "transit_or_after_release"
            elif not sign:
                e["reason"] = "direction_unresolved"
            elif t is None:
                e["reason"] = "touch_after_last_legal_t"
            elif not readable:
                e["reason"] = "reference_expired"
            elif e["adjustable"] == "?":
                e["reason"] = "uncertain_action_clock"
            elif not e["adjustable"]:
                e["reason"] = "no_remaining_same_direction_command"
            else:
                e.update(qualified=1, reason="qualified")
            events.append(e)
    return events, bursts


def select(row, events):
    # No visual, performance or sampling-dependent factor is allowed here.
    if not events:
        events.append(dict(split=row["split"], episode=row["episode"], event_id=row["episode"] + "_000",
                           event_type="none", primary=0, cue="", onset=None, confirm=None, t=None,
                           adjustable_until=None, adjustable="?", cue_reliable="?", qualified=0,
                           reason=("no_segment_" + row["reason"] if row["reason"] != "included"
                                   else "no_confirmed_bilateral_change")))
    chosen = next((e for e in events if e["qualified"]), None)
    if chosen is None:
        chosen = next((e for e in events if e["cue"] and e["event_type"] != "undirected"),
                      next((e for e in events if e["cue"]), events[0]))
    chosen["primary"] = 1
    return chosen


def verified(a, ep):
    path = a.out / "sensors" / (ep + ".npz")
    rec = json.loads(load(path.with_suffix(".json")))
    require(rec["segment"] == a.allowed[ep] and sha(path) == rec["data_sha256"], "unverified sensors")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def event_tables(a):
    events, bursts, blind, summary, inventory = [], [], [], {}, []
    for original in a.all_rows:
        ep = original["episode"]
        r = a.allowed.get(ep, original)
        included = ep in a.allowed
        grid_times = grid(r["start"], r["stop"]) if included else []
        group = dict(split=r["split"], episode=ep)
        inventory.append(dict(**group, start=r["start"], stop=r["stop"], windows=r["windows"],
                              reason=r["reason"], over_gauze=r.get("over_gauze"),
                              stand_release=r.get("stand_release"), first_t=min(grid_times, default=None),
                              last_t=max(grid_times, default=None)))
        evs, raw = changes(r, verified(a, ep)) if included else ([], [])
        select(r, evs)
        events.extend(evs)
        bursts.extend(raw)
        if not included:
            continue
        for e in evs:
            # Empty t remains empty. audit_t is a separate descriptive fallback,
            # never used as an event decision, for trajectories with no opportunity.
            fallback = min(grid_times, key=lambda v: abs(v - (e["confirm"] or r["over_gauze"])))
            audit_t = e["t"] if e["t"] is not None else fallback
            e["audit_t"] = audit_t
            blind.append(dict(**group, event_id=e["event_id"], start=r["start"], stop=r["stop"],
                              t=e["t"], hdf5_path=r["hdf5_path"], audit_t=audit_t,
                              clip_start=audit_t-31, clip_stop=audit_t+1))
    for split in ("train", "val"):
        sub = [e for e in events if e["split"] == split]
        main = [e for e in sub if e["primary"]]
        require(len(main) == len({e["episode"] for e in main}) == (174 if split == "train" else 22),
                "trajectory count changed")
        summary[split] = dict(trajectories=len(main), segments=sum(r["split"] == split for r in a.allowed.values()),
                              confirmed=sum(e["onset"] is not None for e in sub),
                              qualified=sum(e["qualified"] for e in sub),
                              primary_reasons=dict(collections.Counter(e["reason"] for e in main)))
    files = []
    for name, data in (("inventory.csv", inventory), ("event_candidates.csv", events),
                       ("bursts.csv", bursts), ("blind/index.csv", blind)):
        path = a.out / name
        table(path, data, list(dict.fromkeys(k for item in data for k in item)))
        files.append(path)
    a.receipt("events", files, summary, ["Visibility pending. Use blind/index.csv to audit images without labels.",
                                       "No true first contact or online planning times."])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    a = Archive(parser.parse_args().out)
    require((a.out / "READY_sensors.json").is_file(), "sensors not complete")
    event_tables(a)
