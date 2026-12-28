"""Summarize existing online gate traces at verified event clocks.

These are within-episode descriptors, not counterfactual effects. Every episode
contributes at most one comparison per gate and event. No event is synthesized.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import statistics as st

from adaptive_plan import emit, require, tabulate

TM_EVENTS = (
    ("tactile_readable", "first_fusion_read_t"),
    ("first_clear_choice", "selection_request_t"),
    ("withdrawal_confirmed", "first_rejection_confirm_i"),
    ("reexploration_motion", "first_next_motion_request_t"),
    ("target_root_lift", "target_lift_i"),
    ("placement_geometry", "geometry_i"),
)
UNI_EVENTS = (("first_arrival", "first_pad_state"),)


def event_pair(tick, stride, requests):
    if tick is None or tick=="":
        return {"reason":"event_absent_or_unknown"}
    tick=int(tick)
    following = ((tick + stride - 1)//stride)*stride
    previous = following-stride
    out = dict(tick=tick, previous_t=previous, follow_t=following)
    if following not in requests:
        return {"reason":"no_active_following_request", **out}
    if previous not in requests:
        return {"reason":"no_active_prior_request", **out}
    a,b = requests[previous], requests[following]
    return dict(**out, prior=a, following=b, delta=b-a, reason="paired")


def identity(row):
    return row["queue"],row["mode"],int(row["seed"]),int(row["scene"])


def summarize(episodes, gates):
    index = {identity(r):r for r in episodes}
    require(len(episodes)==len(index),"duplicate score")
    requests = defaultdict(dict)
    all_active = {}
    for row in gates:
        key = (*identity(row),row["gate"])
        require(key[:-1] in index, "gate without a scored episode")
        if row["axis"] == "all_active":
            require(key not in all_active,"duplicate gate record")
            all_active[key]=row
        elif row["axis"] == "request_t":
            t = int(row["value"])
            require(t not in requests[key] and int(row["n"])==20*16, "duplicate or partial request")
            requests[key][t]=float(row["mean"])
    require(set(requests)==set(all_active),"missing active trace")
    records, buckets, online = [], defaultdict(list), defaultdict(list)
    for key,values in requests.items():
        row=index[key[:-1]]
        stats=all_active[key]
        q,m,s,scene,g=key
        u=q=="U1"
        stride=8 if u else 4
        require(all(t%stride==0 and 0<=t<int(row["steps"]) for t in values), "off-grid request")
        require(int(stats["n"])==len(values)*20*16, "wrong active sample count")
        online[q,m,g].append(stats)
        for event,field in UNI_EVENTS if u else TM_EVENTS:
            item=event_pair(row[field],stride,values)
            records.append(dict(queue=q,mode=m,seed=s,scene=scene,gate=g,event=event,**item))
            buckets[q,m,g,event].append(item)
    summary=[]
    for (q,m,g,event),rows in sorted(buckets.items()):
        n=Counter(r["reason"] for r in rows)
        changes=[r["delta"] for r in rows if r["reason"]=="paired"]
        summary.append(dict(queue=q,mode=m,gate=g,event=event,episodes=len(rows),
                missing_event=n["event_absent_or_unknown"],no_follow=n["no_active_following_request"],
                no_prior=n["no_active_prior_request"],paired=len(changes),
                mean_delta=st.mean(changes) if changes else None,
                median_delta=st.median(changes) if changes else None,
                median_abs_delta=st.median(map(abs,changes)) if changes else None,
                increased=sum(x>0 for x in changes),decreased=sum(x<0 for x in changes)))
    decomposition=[]
    for (q,m,g),rows in sorted(online.items()):
        shares = ("request_t_share","tau_share","action_share","interaction_share")
        vary=[r for r in rows if all(r[k]!="" for k in shares)]
        for r in vary:
            require(abs(sum(float(r[k]) for k in shares)-1) < 1.e-4, "invalid gate decomposition")
        formed={f"episode_median_{k}":st.median(float(r[k]) for r in rows)
                for k in ("p05","p50","p95")}
        formed.update({f"episode_mean_{k}":(st.mean(float(r[k]) for r in vary) if vary else None)
                       for k in shares})
        decomposition.append(dict(queue=q,mode=m,gate=g,episodes=len(rows),
                with_variance=len(vary),values=sum(int(r["n"]) for r in rows),
                low=sum(int(r["le_005"]) for r in rows),high=sum(int(r["ge_095"]) for r in rows),
                **formed))
    return {"event_gate_pairs":records, "event_gate_summary":summary,"online_gate_axes":decomposition}


def run(folder,out):
    def read(path):
        with (folder/path).open() as f:
            yield from csv.DictReader(f)
    tables=summarize(list(read("episodes.csv")),read("online_gates.csv"))
    out.mkdir(parents=True,exist_ok=False)
    for name,data in tables.items():
        fields=dict.fromkeys(k for r in data for k in r)
        emit(out / (name+".csv"),tabulate([{**fields,**r} for r in data]))
    print({k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    run(opts.audit,opts.out)
