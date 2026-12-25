"""Post-freeze audit of workspace proxies against uncropped dual-camera context.

The observed region is a supplementary manual judgement. It neither changes a
cue nor selects another event. In particular, a wrong region is not an absence
of the original cue. Its task relevance is unresolved.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import h5py
from PIL import Image

from scripts.timeline_fr3_archive import (Archive, STREAMS, images, load, policy_image, require,
                                         rows, sha, table)
from scripts.timeline_fr3_events import verified, workspace
from scripts.timeline_fr3_review import png, review_list


def contexts(a):
    """Optional reconstruction of the local confirmation and decision panels."""
    dst = a.out / "cache" / "context"
    dst.mkdir(parents=True, exist_ok=False)
    events = {e["event_id"]: e for e in rows(a.out / "event_candidates.csv")}
    by_ep = defaultdict(list)
    for clip in review_list(a):
        by_ep[clip["episode"]].append(clip)
    for ep, clips in by_ep.items():
        r, d = a.allowed[ep], verified(a, ep)
        with h5py.File(r["hdf5_path"], "r") as h:
            for clip in clips:
                e = events[clip["event_id"]]
                sheet = Image.new("RGB", (1024, 256))
                for i, key in enumerate(("confirm", "audit_t")):
                    frame = int(e[key] or e["audit_t"])
                    for j, stream in enumerate(STREAMS[:2]):
                        buf = images(h, r, frame, frame+1, stream)[0]
                        require(hashlib.sha256(buf).hexdigest().encode() == d[stream][frame-r["start"]],
                                "mismatched panel")
                        sheet.paste(Image.fromarray(policy_image(buf)), (256*(2*i+j), 0))
                png(dst / (clip["tag"] + ".png"), sheet)


def compare(phase, observed):
    require(observed in ("gauze", "stand", "approach", "unknown"), "invalid region")
    if phase == observed:
        return "consistent", "supported"
    if observed == "approach":
        return "approach", "unknown"
    if observed == "unknown":
        return "unresolved", "unknown"
    return "other_region", "unknown"


def role_table(a):
    frozen = json.loads(load(a.out / "READY_events.json"))["artifacts"]
    for name in ("event_candidates.csv", "inventory.csv"):
        require(sha(a.out / name) == frozen[name], "event archive changed")
    reviewed = rows(a.out / "role_annotations.csv")
    ann = {item["event_id"]: item for item in reviewed}
    require(len(ann) == len(reviewed), "duplicate annotation")
    clips = {c["event_id"]: c for c in review_list(a)}
    episodes = defaultdict(list)
    for item in rows(a.out / "event_candidates.csv"):
        episodes[item["episode"]].append(item)
    result = []
    for ep, events in episodes.items():
        r = a.allowed.get(ep)
        if r:
            d = verified(a, ep)
            zones = workspace(d["pose"])
            start, stop = r["start"], r["stop"]
            times = d["source_timestamp"]
            gz, sr = r["over_gauze"], r["stand_release"]
        previous = 0
        for idx, e in enumerate(events, 1):
            eid = e["event_id"]
            entry = ann.pop(eid, None)
            require(bool(e["cue"]) == bool(entry), "incomplete review")
            q = dict(**e, order=idx if e["onset"] else None,
                     episode_events=sum(bool(v["confirm"]) for v in events),
                     prev_event=events[idx-2]["event_id"] if idx > 1 else "",
                     next_event=events[idx]["event_id"] if idx < len(events) else "",
                     tag=clips.get(eid, {}).get("tag"), image_role="", role_note="",
                     phase_check="no_assigned_cue", task_relevance="unknown")
            if r:
                for key in ("start", "stop", "over_gauze", "stand_release"):
                    q[key] = r[key]
                for key in ("start", "over_gauze", "stand_release", "reference", "onset", "confirm", "t",
                            "adjustable_until", "last_adjustable_t", "next_command", "audit_t"):
                    if q[key] != "":
                        i = int(q[key]) - start
                        require(0 <= i < len(times), "invalid clock lookup")
                        q[key + "_s"] = float(times[i])
                        q[key + "_from_withdrawal_s"] = float(times[i]-times[0])
                if e["confirm"]:
                    c = int(e["confirm"])
                    require(previous < int(e["onset"]) <= c < stop and e["phase"] == zones[c-start],
                            "event order or original zone changed")
                    previous = c
                    t = int(e["t"]) if e["t"] else None
                    x, y, z = d["pose"][c-start, :3]
                    q.update(x_m=float(x), y_m=float(y), z_m=float(z),
                             y_offset_mm=(float(y)-.045)*1000, phase_at_t=zones[t-start] if t else "",
                             from_gauze_frames=c-gz, to_release_frames=sr-c,
                             from_gauze_s=float(times[c-start]-times[gz-start]),
                             to_release_s=float(times[sr-start]-times[c-start]),
                             direction_pair=e["phase"]+"_"+e["event_type"])
            if entry:
                require(entry["confirm"] == e["confirm"] and q["tag"] == entry["tag"]
                        and entry["context_sha256"] == sha(a.out / "cache/context" / (q["tag"]+".png")),
                        "context or frame changed")
                q.update(image_role=entry["image_role"], role_note=entry["role_note"])
                q["phase_check"], q["task_relevance"] = compare(e["phase"], q["image_role"])
            result.append(q)
    require(not ann and len(episodes) == 196, "extra labels or missing episode")
    return result


def publish(a):
    result = role_table(a)
    exceptions = [q for q in result if q["cue"] and q["task_relevance"] == "unknown"]
    full_context = [q for q in result if q["episode"] in {v["episode"] for v in exceptions}]
    paths = [a.out / "role_annotations.csv"]
    for file, sub in (("phase_order", result), ("phase_exceptions", exceptions),
                      ("exception_trajectories", full_context)):
        paths.append(a.out / (file + ".csv"))
        table(paths[-1], sub, list(dict.fromkeys(k for item in result for k in item)))
    summary = {}
    for split in ("train", "val"):
        q = [e for e in result if e["split"] == split]
        summary[split] = dict(trajectories=len({e["episode"] for e in q}),
                              confirmed=sum(bool(e["confirm"]) for e in q),
                              phase_check=dict(Counter(e["phase_check"] for e in q)),
                              assigned_cues=sum(bool(e["cue"]) for e in q),
                              directed_and_undirected=dict(Counter(e["direction_pair"] for e in q if e["cue"])),
                              qualified=dict(Counter(e["task_relevance"] for e in q if e["qualified"] == "1")),
                              primary_qualified=dict(Counter(e["task_relevance"] for e in q
                                                             if e["qualified"] == e["primary"] == "1")))
    a.receipt("roles", paths, summary, [
        "Post-freeze inspection of coarse physical region, not a replacement for phase or visual labels.",
        "No adjudication by action direction or position alone. Unresolved relevance must never count as absence.",
        "Reference and release times are recorder observations, not physical dispensing or first contact."
    ], units="frames absolute, *_s recorder seconds, y_offset_mm relative to frozen 0.045 m",
       context="confirmation then audit_t, both cameras at policy size. No t imputation from audit_t.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--contexts", action="store_true")
    args = parser.parse_args()
    archive = Archive(args.out)
    if args.contexts:
        contexts(archive)
    else:
        publish(archive)
