"""Time attribution, evidence flow, paired sampling, and later-request diagnostics.

These tables are descriptive. They never feed the frozen selection.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from timeline_window_clock import indices, spaced
from timeline_window_score import VIEWS, classify, visual_map, union
from timeline_window_protocol import CONFIGS, config, read, rows, table, require, save_json


def fr3_summary(folder, out):
    tactile, steps = [], []
    frames = defaultdict(list)
    with (folder/"frames.csv").open() as f:
        for row in csv.DictReader(f):
            frames[row["episode"]].append(row)
    windows = defaultdict(list)
    with (folder/"windows.csv").open() as f:
        for w in csv.DictReader(f):
            if w["config"]=="L4":
                windows[w["episode"]].append(w)
    for ep, grp in frames.items():
        grid = windows[ep]
        clock = np.array([float(r["source_timestamp"]) for r in grp])
        d = np.diff(clock)
        for side in ("left","right"):
            changes = [0]+[i for i,r in enumerate(grp[1:],1) if r["tactile_"+side+"_same"]=="0"]
            unique = [int(w[side+"_distinct"]) for w in grid]
            intervals = np.diff(clock[changes])*1000
            tactile.append(dict(split=grp[0]["split"], episode=ep, side=side, frames=len(grp),
                                transitions=len(d), repeated=len(grp)-len(changes),
                                consecutive_runs=len(changes), median_changed_ms=np.median(intervals),
                                min_distinct=min(unique), median_distinct=np.median(unique), max_distinct=max(unique),
                                clock_steps_over50ms=int((d>.050).sum()), clock_max_ms=d.max()*1000))
    phases = rows(folder/"phase_order.csv")
    for split in ("train","val"):
        starts = [r for r in phases if r["primary"]=="1" and r["split"]==split]
        for name in ("any","gauze","stand"):
            group = [r for r in starts if r["qualified"]=="1" and (name=="any" or r["phase"]==name)]
            strict = [r for r in group if r["strict_t"]]
            steps.append(dict(split=split, region=name, first_qualified=len(group),
                              supported=sum(r["task_relevance"]=="supported" for r in group),
                              squeeze=sum(r["event_type"]=="squeeze" for r in group),
                              loosen=sum(r["event_type"]=="loosen" for r in group),
                              stricter_three_jpegs_decision=len(strict),
                              same_decision=sum(r["strict_t"]==r["t"] for r in strict),
                              median_onset_to_grid_ms=np.median([1000*(float(r["t_s"])-float(r["onset_s"])) for r in group]),
                              median_confirm_to_grid_ms=np.median([1000*(float(r["t_s"])-float(r["confirm_s"])) for r in group])))
    table(out/"fr3_updates.csv",tactile)
    table(out/"fr3_eligibility.csv",steps)


def later_recog(base, run, out):
    events = rows(base/"events.csv")
    normal = [e for e in events if e["adjustable"]=="1" and e["t"] and e["primary_cues"]]
    visibility = visual_map(base/"visibility.csv",normal,"recog")
    extra = visual_map(base/"visibility_extra.csv",normal,"recog")
    require(all(k not in visibility or visibility[k]==v for k,v in extra.items()),"tail label changed")
    visibility.update(extra)
    sends = {(r["episode"],int(r["t"])):r for r in rows(base/"requests.csv")}
    result, cfg = [], config(run)
    for e in normal:
        first, end = int(e["t"]), int(e["last_adjustable_t"])
        other = json.loads(e["later_adjustable_requests"] or "[]")
        require(other == list(range(first+4,end+1,4)), ("subsequent decision gap",e["event_id"]))
        ep, uid = e["episode"],e["event_id"]
        start_tick = int(e["first_touch_tick"])
        cues = e["primary_cues"].split("|")
        ix = {}
        for f in range(max(0,first-31),end+1):
            for cue in cues:
                pair = [visibility[uid,ep,f,v,cue] for v in VIEWS["recog"]]
                ix[cue,f]=tuple(union(x[i] for x in pair) for i in (0,1))
        for t in [first]+other:
            request = sends[ep,t]
            for c in CONFIGS:
                sample = indices(t,cfg[c],repeat=True)
                q = classify(sample,ix,cues,start_tick,5,max(0,t-6))
                result.append(dict(split=e["split"], episode=ep, event_id=uid, primary=e["primary"],
                                   role=e["role"], slot=e["slot"], scene=e["scene"], actor=e["policy"],
                                   config=c, first_t=first, t=t, end_t=end, source_s=request["source_s"],
                                   kind=request["kind"], first=int(first==t), lead_until_commit_ms=50*(end-t),
                                   matched_pair_in_touch_window=int(t-31<=int(e["touch_frame"])<=t),
                                   sensor_path=e["tactile_path"], distinct=len(set(sample)),
                                   indices=spaced(sample), prior_groups=q["prior_groups"], post_groups=q["post_groups"],
                                   coincidence=q["coincidence"], recovered_frames=q["recovered_frames"],
                                   outcome=q["outcome"], strict=q["strict"], any_alternative=q["any_alternative"]))
    table(out/"recog_all_requests.csv",result)
    observed = defaultdict(list)
    for row in result:
        if row["primary"]=="1":
            observed[row["split"],row["config"],row["t"]-row["first_t"]].append(row)
    subset=[]
    for (split,c,dt), study in sorted(observed.items()):
        valid=[row for row in study if row["matched_pair_in_touch_window"]]
        subset.append(dict(split=split,config=c,request_offset_ms=dt*50,records=len(study),
                           scenes=len({r["scene"] for r in study}), fresh_pair_retained=len(valid),
                           **{k:sum(r["outcome"]==k for r in valid) for k in ("new","current","miss","unknown")},
                           strict_new=sum(r["strict"]=="new" for r in valid),
                           any_new=sum(r["any_alternative"]=="new" for r in valid)))
    table(out/"recog_followup.csv",subset)
    stats = []
    for split in ("train","val","dev"):
        primary = [e for e in events if e["split"]==split and e["primary"]=="1"]
        for mode in ("all","align_grasp","unprobed_alternatives"):
            sample = [e for e in primary if mode=="all" or mode==e["role"]]
            ok = [e for e in sample if e["adjustable"]=="1" and e["t"]]
            item = dict(split=split,role=mode,total=len(sample),readable_adjustable=len(ok),
                        n_scenes=len({r["scene"] for r in ok}))
            for name, fn in (("image_from_load",lambda e:int(e["touch_frame"])*50-int(e["first_touch_tick"])*10),
                             ("read_from_load",lambda e:int(e["t"])*50-int(e["first_touch_tick"])*10),
                             ("read_from_approach",lambda e:round(int(e["t"])*50-float(e["raw_approach_s"])*1000)),
                             ("remaining_grid",lambda e:50*(int(e["last_adjustable_t"])-int(e["t"])))):
                v = [fn(e) for e in ok]
                for tag, op in (("min",min), ("median",np.median), ("max",max)):
                    item[f"{name}_{tag}_ms"] = op(v) if v else ""
            stats.append(item)
    table(out/"recog_clock.csv",stats)
    return result


def compare(source, out, follow):
    data = rows(source/"windows.csv")
    g = defaultdict(dict)
    aliases = {(r["event_id"],r["config"]):r for r in follow if r["first"]==1 and r["primary"]=="1"}
    for row in data:
        if row["config"] not in CONFIGS:
            continue
        if row["task"]=="recog" and row["stage"]=="assessable":
            alt = aliases[row["event_id"],row["config"]]
            require(all(row[k]==alt[k] for k in ("indices","outcome","strict","any_alternative")), "episode attribution")
        g[row["task"],row["split"]].setdefault(row["episode"],{})[row["config"]] = row
    comparisons, reasons = [], []
    for (task,split), cases in g.items():
        for left,right in combinations(CONFIGS,2):
            d = Counter()
            for pair in cases.values():
                l, r = pair[left], pair[right]
                require((l["common"],l["event_id"],l["t"])==(r["common"],r["event_id"],r["t"]),"unaligned")
                if l["common"]!="1":
                    d["excluded"]+=1
                    continue
                a,b = l["outcome"]=="new",r["outcome"]=="new"
                d[("both" if b else "lost") if a else ("gained" if b else "neither")]+=1
                d["gained_post2"] += int(l["post2"]<r["post2"])
                d["lost_post2"] += int(l["post2"]>r["post2"])
                d["lost_after_cues"] += int(any(x=="1" and y=="0" for x,y in zip(l["after_cues"],r["after_cues"])))
            comparisons.append(dict(task=task,split=split,reference=left,comparison=right,total=len(cases),
                                    common=len(cases)-d["excluded"], **{k:d[k] for k in ("gained","lost","both","neither",
                                    "gained_post2","lost_post2","lost_after_cues","excluded")}))
        if task=="recog":
            for role in ("align_grasp","unprobed_alternatives"):
                for slot in ("s0","s1","s2"):
                    for c in CONFIGS:
                        scores = [m for m in aliases.values() if m["split"]==split and m["config"]==c and
                                  m["role"]==role and m["slot"]==slot]
                        reasons.append(dict(split=split, role=role, slot=slot, config=c, n=len(scores),
                                            new=sum(r["outcome"]=="new" for r in scores),
                                            fallback_missing=sum(r["any_alternative"]=="new" for r in scores)))
    table(out/"paired_coverage.csv",comparisons)
    table(out/"recog_roles.csv",reasons)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("run","coverage","out"):
        p.add_argument("--"+a,type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    fr3_summary(args.run/"fr3",args.out)
    follow=later_recog(args.run/"recog",args.run,args.out)
    compare(args.coverage,args.out,follow)


if __name__ == "__main__":
    main()
