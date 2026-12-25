"""Validate manual interval judgements and publish unique, unsampled observations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.timeline_fr3_archive import Archive, STREAMS, check_slice, load, require, rows, sha, table
from scripts.timeline_fr3_review import review_list

# One code per view and resolution, position then fine alignment.
CODES = {"A": "11", "P": "10", "T": "1?", "N": "00", "D": "?0", "U": "??"}
DIMENSIONS = ("position", "alignment")


def any_seen(values):
    values = tuple(values)
    require(set(values) <= {"0", "1", "?"}, "invalid visibility")
    if not values:
        return "?"
    if "1" in values:
        return "1"
    return "?" if "?" in values else "0"


def expand(annotations, clip):
    output = {}
    for r in annotations:
        begin, end = int(r["begin"]), int(r["end"])
        require(r["event_id"] == clip["event_id"] and r["tag"] == clip["tag"]
                and 0 <= begin < end <= 32, "invalid review span")
        for view in STREAMS[:2]:
            raw, policy = (r[view[4:] + "_" + size] for size in ("raw", "policy"))
            require(raw in CODES and policy in CODES, "unknown judgement code")
            for j in range(begin, end):
                for k, level in enumerate(DIMENSIONS):
                    key = (clip["episode"], clip["start"] + j, view, clip["family"] + "_" + level)
                    require(key not in output, "overlapping manual spans")
                    output[key] = (CODES[raw][k], CODES[policy][k])
    require(len(output) == 128, "incomplete dual-camera series")
    return output


def reason(key, raw, policy):
    _, _, view, cue = key
    if raw != policy:
        return "resolution_dependent_boundary_or_glare"
    if policy == "?":
        return "ambiguous_edge_exposure_or_occlusion"
    if policy == "1":
        if cue.endswith("alignment"):
            return "target_and_endpoint_separable"
        return "cloth_corner_or_two_edges" if cue.startswith("gauze") else "support_tube_or_rim"
    if cue.endswith("alignment"):
        return "endpoint_or_target_not_resolved"
    if cue.startswith("stand"):
        return "upright_and_rim_obscured"
    return "glare_no_distinct_cloth_edges" if view == "cam_front" else "cloth_cropped_or_obscured"


def visibility(a):
    ann = defaultdict(list)
    for r in rows(a.out / "annotations.csv"):
        ann[r["tag"]].append(r)
    obs, tags = {}, defaultdict(list)
    for c in review_list(a):
        r = a.allowed[c["episode"]]
        check_slice(r["start"], r["stop"], c["start"], c["stop"])
        for key, label in expand(ann.pop(c["tag"]), c).items():
            require(key not in obs or obs[key] == label, f"conflicting repeat {key}")
            obs[key] = label
            tags[key].append(c["tag"])
    require(not ann, "extraneous labels")
    jpeg = {(r["episode"], int(r["frame"]), r["view"]) for r in rows(a.out / "legal_jpeg_index.csv")}
    require(jpeg == {k[:3] for k in obs}, "unreviewed or out-of-bounds JPEG")
    stamps = {(r["episode"], int(r["frame"])): r["source_timestamp"]
              for r in rows(a.out / "frames.csv") if (r["episode"], int(r["frame"]), STREAMS[0]) in jpeg}
    data = []
    for key, (raw, pol) in sorted(obs.items()):
        ep, frame, view, cue = key
        data.append(dict(split=a.allowed[ep]["split"], episode=ep, frame=frame, view=view, cue=cue,
                         raw_visible=raw, visible=pol, reason=reason(key, raw, pol),
                         source_timestamp=stamps[ep, frame], review_tags="|".join(tags[key])))
    return obs, data


def enrich(event, obs):
    e = dict(event)
    e.update(alignment_cue="", alignment_reliable="?", position_now="?", alignment_now="?")
    if not e["cue"]:
        require(e["qualified"] == "0", "no cue assigned to qualified change")
        return e
    e["alignment_cue"] = e["phase"] + "_alignment"
    if not e["t"]:
        require(e["qualified"] == "0", "unavailable decision")
        return e
    t, onset = int(e["t"]), int(e["onset"])
    require(t == int(e["audit_t"]) and t >= int(e["confirm"]) >= onset, "wrong decision")
    for level in DIMENSIONS:
        cue = e["phase"] + "_" + level
        series = {}
        for i in range(t-31, t+1):
            cur = [obs[e["episode"], i, cam, cue] for cam in STREAMS[:2]]
            series[i] = any_seen(label[1] for label in cur)
            if i == t:
                e[level + "_now"] = series[i]
                e[level + "_now_raw"] = any_seen(label[0] for label in cur)
                e[level + "_front"], e[level + "_high"] = cur[0][1], cur[1][1]
                key = "cue_reliable" if level == "position" else "alignment_reliable"
                e[key] = int(series[i] != "?")
        for name, boundary in (("history", t), ("before_onset", onset), ("before_reference", onset-8)):
            e[level + "_" + name] = any_seen(v for i, v in series.items() if i < boundary)
        earlier = [i for i in series if series[i] == "1" and i < t]
        e[level + "_first_history"] = min(earlier, default=None)
        e[level + "_last_history"] = max(earlier, default=None)
        e[level + "_unknown_rows"] = sum(v == "?" for v in series.values())
    return e


def publish(a):
    for stage, files in (("review", ["review_map.csv"]), ("roles", ["phase_order.csv"]),
                         ("local", ["legal_jpeg_index.csv"]), ("timing", ["frames.csv"]),
                         ("events", ["event_candidates.csv"])):
        rec = json.loads(load(a.out / f"READY_{stage}.json"))
        for file in files:
            require(sha(a.out / file) == rec["artifacts"][file], "changed " + file)
    obs, data = visibility(a)
    original = rows(a.out / "event_candidates.csv")
    events = [enrich(e, obs) for e in rows(a.out / "phase_order.csv")]
    require(len(original) == len(events), "event omitted")
    for e, old in zip(events, original):
        require(all(e[k] == v for k, v in old.items() if k != "cue_reliable"), "original proxy changed")
    summary = {}
    for split, n in (("train", 174), ("val", 22)):
        subset = [e for e in events if e["split"] == split]
        main = [e for e in subset if e["primary"] == "1"]
        require(len(main) == len({e["episode"] for e in main}) == n, "denominator")
        s = summary[split] = dict(trajectories=n, records=len(subset),
                                  visibility_rows=sum(r["split"] == split for r in data))
        for name, cohort in (("primary", main), ("all_events", subset)):
            q = [e for e in cohort if e["qualified"] == "1"]
            s[name] = dict(qualified=len(q), task_relevance=dict(Counter(e["task_relevance"] for e in q)),
                           **{level: dict(Counter(e[level+"_now"] for e in q)) for level in DIMENSIONS})
    return events, data, summary


def main(a):
    events, data, summary = publish(a)
    paths = [a.out / name for name in ("events.csv", "visibility.csv", "annotations.csv")]
    table(paths[0], events, list(dict.fromkeys(k for e in events for k in e)))
    table(paths[1], data)
    a.receipt("visibility", paths, summary, [
        "Manual tri-state review. Ambiguous boundaries and obscured endpoints retained.",
        "Rows without assigned cue or t have no evidence score. Their clips are descriptive only.",
        "task_relevance is a separate coarse role audit. Unknown is not evidence against the original cue.",
        "No model or sampling comparison. before_onset uses a change proxy, not pickup or first contact."
    ], annotation_codes=CODES, annotation_index="[begin,end) relative to review_map.csv start",
       code_order=["position", "alignment"], raw_size=[640, 480], policy_size=[256, 256])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(Archive(p.parse_args().out))
