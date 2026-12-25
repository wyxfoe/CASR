"""Candidate-blind eligibility, three-valued visibility and fixed paired decision sets.

train  -> Recog training rows only, never evaluate a validation window in this mode
freeze -> seal the challenger selected by the predeclared ordering
report -> require the immutable freeze and reproduce its training result before confirmation
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from timeline_window_clock import indices, spaced
from timeline_window_protocol import (CONFIGS, config, read, require, rows, save_json, sha, table, verify)

VIEWS = {"recog":("agentview", "wristview"), "fr3":("cam_front", "cam_high")}
NATIVE = {"recog":"R4", "fr3":"L4"}
EVAL = ("new", "current", "miss")
COST = {"L4":4, "L16":16, "D32":32}
ORDER = ["more net newly recovered events", "fewer lost prior cues within the native time span",
         "fewer losses of >=2 post-onset frames", "less input compute at fixed encoder", "shorter span"]
POS = ("position_s0", "position_s1", "position_s2")
STAGES = ("no_segment", "no_fresh_signal", "late", "outside_phase",
          "unknown_signal", "unknown_role", "unknown_visual", "assessable")


def select_row(s):
    return (-s["net"], s["lost_recent"], s["lost_post2"], COST[s["config"]], s["nominal_span_ms"])


def flag(s):
    return int(s) if s in ("1","0") else -1


def union(values):
    """A reliable positive view suffices. Unknown can never prove absence."""
    values = list(values)
    return 1 if 1 in values else -1 if -1 in values else 0


def together(values):
    values = list(values)
    return 0 if 0 in values else -1 if -1 in values or not values else 1


def group(ix, hits):
    n = len(ix)//2
    return "".join(k for k, g in zip("EL",(ix[:n],ix[n:])) if set(g).intersection(hits)) or "-"


def mixing(a, b):
    if "-" in (a,b):
        return "missing"
    same = set(a) & set(b)
    other = any(i != j for i in a for j in b)
    return "both" if same and other else "within" if same else "separate"


def stage(task, event, role):
    if task == "recog":
        if event["tactile_reliable"] != "1" or not event["t"] or event["adjustable"] == "-1":
            return "unknown_signal"
        if event["adjustable"] != "1":
            return "late"
        if not event["primary_cues"]:
            return "unknown_role"
        return "assessable"
    why = event["reason"]
    if why.startswith("no_segment"):
        return "no_segment"
    if why == "no_confirmed_bilateral_change":
        return "no_fresh_signal"
    if why in ("touch_after_last_legal_t","no_remaining_same_direction_command"):
        return "late"
    if why == "transit_or_after_release":
        return "outside_phase"
    if event["qualified"] != "1":
        return "unknown_signal"
    return "assessable" if role == "supported" else "unknown_role"


def visual_map(path, events, task, corrections=()):
    """Store both original and policy labels. Keep cases with no pixels out of the vote."""
    fixes = {(r["episode"],int(r["frame"]),r["view"],r["cue"],r["level"]) for r in corrections
             if r["domain"] == task and r["resolution"] == "unknown"}
    ids, allowed = {r["event_id"] for r in events}, {r["episode"] for r in events}
    index = {}
    with path.open() as buf:
        for r in csv.DictReader(buf):
            if r["episode"] not in allowed or (task == "recog" and r["event_id"] not in ids):
                continue
            key = (r["episode"],int(r["frame"]),r["view"],r["cue"])
            code = tuple(-1 if (*key,k) in fixes else flag(r[k]) for k in ("visible","raw_visible"))
            k = (r["event_id"] if task=="recog" else "", *key)
            require(k not in index or index[k] == code, "different labels on the same review key")
            index[k] = code
    return index


def event_fields(task, e, props, role, clock, requests):
    ep = e["episode"]
    t = int(e["t"]) if e["t"] else None
    status = stage(task,e,role)
    if task == "recog":
        cues = list(filter(None, e["primary_cues"].split("|")))
        require(set(cues) <= set(POS), "unregistered position cue")
        anchor = int(e["first_touch_tick"]) if e["first_touch_tick"] else None
        last = e["last_adjustable_t"]
        if status == "assessable":
            j = requests[ep, t]
            require(t == int(e["first_read_t"]) and int(j["observation_t"]) == t and
                    t >= 0 and t%4 == 0 and t <= int(last) and int(e["confirm_tick"]) == anchor+4 and
                    t*5 >= max(int(e["confirm_tick"]), int(e["touch_confirm_frame"])*5)
                    and t-int(e["touch_frame"]) <= 31 and int(e["commit_source_t"]) >= t,
                    ("unsupported touch decision",e["event_id"]))
            require(int(e["commit_source_t"]) == int(e["commit_frame"])//4*4 and
                    abs(float(j["source_s"])-float(e["t_source_s"])) < 1e-5, "wrong action clock")
        kind = "offline_projection" if e["split"] != "dev" else "executed_request"
        if t is None:
            kind = "unresolved"
        lo, hi = 0, int(props["n_frames"])
        scale = 5
        first, sensor = e["first_touch_s"], e["touch_frame"]
        arm = e["policy"]
        category = e["role"]
        reference = e["scene"]
        truly_previous = e["strict_previous_t"]
        path = e["tactile_path"]
        reason = e["missing_reason"] or e["adjust_reason"]
        confirm = e["confirm_s"]
        when = e["t_source_s"]
    else:
        cues = [e["cue"]] if e["cue"] else []
        anchor = int(e["onset"]) if e["onset"] else None
        last = e["last_adjustable_t"]
        kind = "offline_grid" if t is not None else "unresolved"
        lo, hi = (int(props[k]) if props[k] else None for k in ("start","stop"))
        scale = 1
        first, sensor = e["onset_s"], e["onset"]
        confirm = e["confirm_s"]
        arm, category, reference, path = "demonstration", e["phase"], ep, ""
        reason = e["reason"] if e["qualified"]!="1" else role
        truly_previous = e["strict_t"]
        when = e["t_s"]
        if e["qualified"] == "1":
            require(lo <= t-31 and t+16 < hi and (t-31)%8 == 0 and
                    anchor <= int(e["confirm"]) <= t <= int(last) and int(e["next_command"]) > t and
                    abs(clock[ep,t]-float(when)) < 1e-6, ("illegal Dispense window", e["event_id"]))
    entry = dict(task=task, split=e["split"], episode=ep, event_id=e["event_id"], primary=int(e["primary"]),
                 scene=reference, actor=arm, request_kind=kind, t=t, request_source_s=when,
                 onset_s=first, confirm_s=confirm, image_onset=sensor, last_adjustable=last,
                 role=category, relevance=role, cues="|".join(cues), tactile_path=path,
                 reason=reason, alternate_t=truly_previous, stage=status)
    return entry, t, anchor, scale, lo, hi, cues


def characterize(current, hist):
    """One vote per event even when multiple separately required cues are missing."""
    require(current and set(current) == set(hist), "attempt to score unrelated cues")
    if any(current[c] == 0 and hist[c] == 1 for c in current):
        return "new"
    if all(v == 1 for v in current.values()):
        return "current"
    if any(v == -1 or (v == 0 and hist[c] == -1) for c,v in current.items()):
        return "unknown"
    return "miss"


def classify(frames, labels, cues, anchor, scale, native_start, raw=0, level="primary"):
    """frames includes the current observation. History strictly excludes it, even when padded."""
    t = frames[-1]
    history = sorted(set(f for f in frames if f < t))
    before = [f for f in history if f*scale < anchor]
    after = {f for f in frames if f*scale >= anchor}
    recent = [f for f in history if f >= native_start]
    now = {c: labels[c,t][raw] for c in cues}
    def summary(ts):
        return {c:union(labels[c,f][raw] for f in ts) for c in cues}
    past, pre, retained, post = map(summary,(history,before,recent,after))
    available = {c:{f for f in history if labels[c,f][raw] == 1} for c in cues}
    recovered = {c for c in cues if not now[c] and past[c] == 1}
    witnesses = sorted(set().union(*(available[c] for c in recovered)))
    hits = sorted(set().union(*available.values()))
    group_pre = group(frames,set(witnesses).intersection(before))
    group_post = group(frames,after)
    def encode(values):
        return "".join("?" if values[c] == -1 else str(values[c]) for c in cues)
    return dict(outcome=characterize(now,past), strict=characterize(now,pre),
                any_alternative=characterize({"any":union(now.values())}, {"any":union(past.values())}),
                current=encode(now), sampled=encode(past), prior=encode(pre), recent=encode(retained),
                after_cues=encode(post), post2=int(len(after)>=2), post_frames=len(after),
                before_frames=len(before), history_hit_frames=spaced(hits), recovered_frames=spaced(witnesses),
                recovered_cues="|".join(sorted(recovered)), visible_groups=group(frames,hits),
                prior_groups=group_pre, post_groups=group_post, coincidence=mixing(group_pre,group_post),
                groups=mixing(group(frames,set(hits).intersection(before)),group_post),
                cue_frames="|".join(spaced(sorted(available[c])) for c in cues),
                group_hits="|".join(group(frames,available[c]) for c in cues),
                level=level)


def variants(task, e, cues):
    yield "primary",cues
    if task == "recog":
        yield "layout",list(POS)
        yield "surface",["surface_"+e["slot"]] if e["slot"] else []
    else:
        yield "alignment",[c.replace("_position","_alignment") for c in cues]


def calculate(task,e,prop,role,clocks,requests,vis,matrix):
    base, t, anchor, scale, lo, hi, cues = event_fields(task,e,prop,role,clocks,requests)
    if base["stage"] != "assessable":
        return [dict(**base, config=c, outcome="excluded", level="primary") for c in matrix]
    ep = e["episode"]
    def clock(i):
        return (float(prop["source_frame0_s"])+i*.05 if task=="recog" else clocks[ep,i])
    native = indices(t,matrix[NATIVE[task]],lo,hi,task=="recog")
    earliest = max(lo,t-31)
    labels = {}
    answers = []
    for level, items in variants(task,e,cues):
        if not items:
            continue
        for f in range(earliest,t+1):
            for cue in items:
                pair = [vis.get((e["event_id"] if task=="recog" else "",ep,f,v,cue)) for v in VIEWS[task]]
                if level=="primary":
                    require(all(v is not None for v in pair), ("missing annotation",ep,t,f,cue))
                pair = [v if v is not None else (-1,-1) for v in pair]
                labels[cue,f] = tuple(union(v[i] for v in pair) for i in (0,1))
                labels[cue,f,"views"] = [x[0] for x in pair]
        continuous = list(range(earliest,t+1))
        if len(continuous)%2:
            continuous.insert(0,earliest)
        dense = classify(continuous,labels,items,anchor,scale,native[0])
        rescued = sum(1 in labels[k,t,"views"] and 0 in labels[k,t,"views"] for k in items)
        enough = sum(all(labels[k,t,"views"][i] == 1 for k in items) for i in (0,1))
        views = "|".join("".join("?" if f < 0 else str(f) for f in labels[k,t,"views"]) for k in items)
        for c, spec in matrix.items():
            ix = indices(t,spec,lo,hi,task=="recog")
            half = len(ix)//2
            require(len(ix) == spec["T"] and ix[-1]==t and min(ix)>=lo, "invalid sample")
            hit = classify(ix,labels,items,anchor,scale,native[0],level=level)
            previous = t-(4 if task=="recog" else 8)
            shared = ""
            if previous >= (lo if task=="recog" else lo+31):
                shared = len(set(ix) & set(indices(previous,spec,lo,hi,task=="recog")))
            out = dict(**base,config=c, **hit, analyzed_cues="|".join(items),
                       raw_outcome=classify(ix,labels,items,anchor,scale,native[0],raw=1)["outcome"],
                       continuous=dense["outcome"], current_views=views, views_sufficient=enough,
                       view_rescue=int(rescued>0), span_ms=round(1000*(clock(t)-clock(ix[0])),6),
                       unique=len(set(ix)), pad=len(ix)-len(set(ix)), shared_previous=shared,
                       indices=spaced(ix), early=spaced(ix[:half]), late=spaced(ix[half:]),
                       times=spaced(round(clock(i),8) for i in ix))
            answers.append(out)
    return answers


def compare_sets(data, matrix, common_all=False):
    grouped, evaluations, out = defaultdict(dict), [], []
    for row in data:
        key = (row["task"],row["split"],row["level"],row["primary"],row["event_id"])
        require(row["config"] not in grouped[key], "duplicate episode vote")
        grouped[key][row["config"]] = row
    for key, studies in grouped.items():
        task, split, level, primary, event = key
        require(set(studies) == set(matrix) and len({s["t"] for s in studies.values()}) == 1, "unmatched decisions")
        baseline = studies[NATIVE[task]]
        # Non-candidate strides are descriptive. An uncertain d6/d7 cannot delete
        # an observable member of the GPU matrix. Also export the all-stride intersection.
        complete = int(all(s["outcome"] in EVAL for s in studies.values()))
        core = int(all(s["outcome"] in EVAL for c,s in studies.items() if c in CONFIGS))
        for name, trial in studies.items():
            common = complete if common_all or name not in CONFIGS else core
            verdict = trial["stage"]
            pair = ""
            def lost(metric):
                # Do not score a left-censored or ambiguous view as a loss of a positive.
                return int(any(a=="1" and b=="0" for a,b in zip(baseline[metric], trial[metric])))
            if verdict=="assessable" and not common:
                verdict = "unknown_visual"
            if common:
                a, b = baseline["outcome"]=="new",trial["outcome"]=="new"
                pair = ("both" if b else "lost") if a else ("gained" if b else "neither")
            evaluations.append(dict(trial, common=common, all_common=complete, verdict=verdict, paired=pair,
                                    lost_recent=lost("recent") if common else "",
                                    lost_after_cue=lost("after_cues") if common else "",
                                    lost_post2=int(baseline["post2"]>trial["post2"]) if common else ""))
    group = defaultdict(list)
    for r in evaluations:
        group[r["split"],r["level"],r["primary"],r["config"]].append(r)
    for (split,level,primary,c), g in group.items():
        if primary:
            require(len(g) == len({r["episode"] for r in g}), "multiple primary events")
        eligible = [r for r in g if r["common"]]
        n = len(eligible)
        counts = Counter(r["verdict"] for r in g)
        matches = Counter(r["outcome"] for r in eligible)
        pairs = Counter(r["paired"] for r in eligible)
        require(set(counts) <= set(STAGES) and sum(matches.values()) == n == counts["assessable"], "invalid flow")
        spans = [r["span_ms"] for r in eligible]
        def median(seq):
            return round(float(np.median(seq)),6) if len(seq) else ""
        spec = matrix[c]
        pre = [r for r in eligible if r["pad"]==0]
        item = dict(task=task, split=split, level=level, primary=primary, config=c, baseline=NATIVE[task],
                    panel="all_strides" if common_all or c not in CONFIGS else "primary_four",
                    T=spec["T"], d=spec["d"], nominal_span_ms=round(-spec["offsets"][0]*1000/(20 if task=="recog" else 30),3),
                    total=len(g), scenes=len({r["scene"] for r in g}),
                    evaluable_scenes=len({r["scene"] for r in eligible}),
                    **{s:counts[s] for s in STAGES},
                    unknown=sum(counts[k] for k in STAGES if k.startswith("unknown")),
                    individual_evaluable=sum(r["outcome"] in EVAL for r in g),
                    stage_eligible=sum(r["stage"] in ("unknown_role","assessable") for r in g),
                    **{k:matches[k] for k in EVAL}, strict_new=sum(r["strict"]=="new" for r in eligible),
                    strict_unknown=sum(r["strict"]=="unknown" for r in eligible),
                    any_new=sum(r["any_alternative"]=="new" for r in eligible),
                    raw_new=sum(r["raw_outcome"]=="new" for r in eligible),
                    raw_unknown=sum(r["raw_outcome"]=="unknown" for r in eligible),
                    pre_and_post2=sum(r["before_frames"]>=1 and r["post2"] for r in eligible),
                    post2=sum(r["post2"] for r in eligible),
                    misses_vs_all_frames=sum(r["continuous"]=="new" and r["outcome"]!="new" for r in eligible),
                    **{k:pairs[k] for k in ("gained","lost","both","neither")}, net=pairs["gained"]-pairs["lost"],
                    **{k:sum(r[k] for r in eligible) for k in ("lost_recent","lost_post2","lost_after_cue","view_rescue")},
                    cross_camera_only=sum(r["outcome"]=="current" and r["views_sufficient"]==0 for r in eligible),
                    no_pad_n=len(pre), no_pad_new=sum(r["outcome"]=="new" for r in pre),
                    min_unique=min((r["unique"] for r in eligible),default=""),
                    median_shared=median([r["shared_previous"] for r in eligible if r["shared_previous"]!=""]),
                    span_ms=median(spans), p10_ms=round(float(np.quantile(spans,.1)),6) if spans else "",
                    p90_ms=round(float(np.quantile(spans,.9)),6) if spans else "",
                    **{"groups_"+k:sum(r["groups"]==k for r in eligible) for k in ("separate","within","both","missing")})
        require(item["new"] == item["gained"]+item["both"] and
                item["new"]+item["miss"]+item["current"] == item["assessable"], "invalid overlap")
        out.append(item)
    return evaluations, out


def rectangular(data):
    keys = tuple(dict.fromkeys(k for item in data for k in item))
    return [{k:item.get(k,"") for k in keys} for item in data]


def domain(run, task, splits, overrides=(), *, common_all=False):
    root = run/task
    matrix = {k:m for k,m in config(run).items() if m[task]}
    protocol = read(run/"protocol.json")
    require(list(matrix)==protocol["timeline"]["domains"][task], "window mismatch")
    events = [e for e in rows(root/"events.csv") if e["split"] in splits]
    catalog = {r["episode"]:r for r in rows(root/"inventory.csv") if r["split"] in splits}
    require(set(catalog)=={e["episode"] for e in events if e["primary"]=="1"} and
            len(catalog)==sum(e["primary"]=="1" for e in events), "missing primary event")
    vis = visual_map(root/"visibility.csv",events,task,overrides)
    fr3_times, sends, roles = {}, {}, {}
    if task=="fr3":
        with (root/"frames.csv").open() as f:
            fr3_times = {(r["episode"],int(r["frame"])):float(r["source_timestamp"])
                         for r in csv.DictReader(f) if r["split"] in splits}
        roles = {r["event_id"]:r["task_relevance"] for r in rows(root/"phase_order.csv")}
    else:
        sends = {(r["episode"],int(r["t"])):r for r in rows(root/"requests.csv") if r["split"] in splits}
    data = []
    for e in events:
        data.extend(calculate(task,e,catalog[e["episode"]],roles.get(e["event_id"],"assigned"),
                              fr3_times,sends,vis,matrix))
    return compare_sets(data,matrix,common_all)


def primary(rows):
    return [r for r in rows if r["primary"] and r["level"]=="primary"]


def recompute_train(run):
    _, summaries = domain(run,"recog",("train",))
    scored = primary(summaries)
    require(all(r["total"]==80 and r["assessable"]>0 for r in scored) and len(scored)==8, "training scope")
    return [r for r in scored if r["config"] in CONFIGS]


def shortlist(run):
    training = recompute_train(run)
    challengers = sorted([r for r in training if r["config"] in COST], key=select_row)
    require(len(challengers) == 3, "wrong number of challengers")
    return dict(run_id=run.name, protocol_sha256=sha(run/"protocol.json"),
                method_sha256=sha(run/"recog/method.json"), criteria=ORDER, reference="R4", scope="Recog train",
                candidate=challengers[0]["config"], rank=[r["config"] for r in challengers],
                train_scores=training,
                freeze_reason="Fixed even without gains. Test only one primary direction, no reselection.",
                training_inputs=hashlib.sha256(json.dumps(training,sort_keys=True).encode()).hexdigest())


def run_analysis(a):
    if a.mode=="train":
        data = recompute_train(a.run)
        table(a.out,data)
        print([(r["config"],r["assessable"],r["new"],r["lost_recent"],r["lost_post2"]) for r in data])
        return
    selected = shortlist(a.run)
    if a.mode=="freeze":
        selected.update(frozen_utc=datetime.now(timezone.utc).isoformat(), scoring_script=sha(__file__))
        save_json(a.out,selected)
        a.out.chmod(0o444)
        print(a.out,sha(a.out),selected["candidate"])
        return
    require(a.freeze, "a pre-existing freeze is mandatory")
    frozen = read(a.freeze)
    require({k:frozen[k] for k in selected} == selected, "training decision changed")
    edits = rows(a.adjudication) if a.adjudication else []
    windows, summaries, descriptive = [], [], []
    for task in a.domains:
        splits = ("train","val","dev") if task=="recog" else ("train","val")
        fits, tab = domain(a.run,task,splits,edits)
        windows.extend(fits)
        summaries.extend(tab)
        _, common = compare_sets([r for r in primary(fits)],{k:m for k,m in config(a.run).items() if m[task]},True)
        descriptive.extend(common)
    a.out.mkdir(exist_ok=False, parents=True)
    if "recog" in a.domains:
        require([s for s in primary(summaries) if s["task"]=="recog" and s["split"]=="train" and s["config"] in CONFIGS]
                == selected["train_scores"], "training or adjudication drift")
        confirmation = [s for s in primary(summaries) if s["split"]=="val" and s["task"]=="recog"
                        and s["config"] in (selected["reference"],selected["candidate"])]
        require(len(confirmation)==2, "one held comparison")
        save_json(a.out/"confirmation.json",dict(freeze_sha256=sha(a.freeze),comparison=confirmation))
    table(a.out/"coverage_summary.csv",primary(summaries))
    table(a.out/"all_summaries.csv",summaries)
    table(a.out/"all_stride_common.csv",descriptive)
    table(a.out/"windows.csv",rectangular(primary(windows)))
    table(a.out/"all_events_windows.csv",rectangular(windows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","freeze","report"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--adjudication",type=Path)
    p.add_argument("--domains",choices=VIEWS,nargs="+",default=list(VIEWS))
    run_analysis(p.parse_args())
