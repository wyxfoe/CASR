"""Independently reconcile the six historical task scores with raw receipts.

The 240 Recog 07 preset cases, diagnostic footage and historical replays are
excluded from the regular development denominator. Nothing here calls a policy.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from pathlib import Path

from campaign_shared_plan import read, write, sha
from campaign_shared_ledger import records, require

NOMINAL={"weight_classification":28,"hardness_classification":28,"recog/03":40,
         "recog/07":40,"precision/04":30,"dynamic/00":30}
POLICIES=("vision","parallel","query","hybrid","act_tactile","pi05","act","diffusion")


def check_source(x,r):
    source=x/r["source"]
    require(sha(source)==r["source_sha256"],"changed source "+str(source))
    rec=read(source)
    if "/" in r["task"]:
        require(rec["status"]=="completed" and rec["score_complete"] and
                rec["successes"]==sum(item["success"] for item in rec["episodes"]) and
                int(rec["episodes_requested"])==len(rec["episodes"])==5,
                "incomplete TacMind checkpoint evaluation")
        ep=[e for e in rec["episodes"] if e["seed"]==int(r["scene"])]
        require(len(ep)==1 and ep[0]["status"]=="completed" and ep[0]["steps"]==int(r["steps"]),
                "incomplete or repeated scene")
        outcome=ep[0]["success"]
    else:
        require(rec["seed"]==int(r["scene"]) and rec["mode"]==r["policy"] and
                rec["task"]==r["task"] and rec["controls"]==int(r["steps"]) and
                (rec["ticks"]+1)//2==rec["controls"] and rec["weights"]==r["checkpoint"],
                "OpenViTac identity or clock mismatch")
        outcome=rec["success"]
    require(isinstance(outcome,bool) and int(outcome)==int(r["success"]), "changed official outcome")


def export(path,rows):
    with path.open("x",newline="") as stream:
        w=csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def table(items,cohort,configuration):
    """Use the actual pairing keys. A missing pair never becomes a failure."""
    groups={p:{(r.get("look",""),r["scene"]):int(r["success"]) for r in items if r["policy"]==p}
            for p in POLICIES}
    require(sum(map(len,groups.values()))==len(items) and all(not g or set(g)==set(groups["query"])
            for g in groups.values()),"unmatched or duplicate scenes")
    row=dict(cohort=cohort,task=items[0]["task"],configuration=configuration,
             n_per_policy=len(groups["query"]),total=len(items),success=sum(int(r["success"]) for r in items))
    row.update({k:sum(g.values()) if g else "" for k,g in groups.items()})
    for key in ("vision","parallel"):
        q=groups["query"]
        reference=groups[key]
        diff=[v-reference[k] for k,v in q.items()]
        row["query_only_vs_"+key]=diff.count(1)
        row[key+"_only_vs_query"]=diff.count(-1)
        row["same_as_"+key]=diff.count(0)
    return row


def census(x, inventory, out):
    original=x/"docs/results/casr_development/failure_analysis.csv"
    old=[r for r in records(original) if r["benchmark"] in ("TacMind","OpenViTac")]
    prior={(r["task"],r["policy"],r["scene_seed"]):r for r in old}
    regular=[r for r in records(inventory/"inventory.csv") if r["group"]=="nominal"]
    presets=records(inventory/"presets.csv")
    require(len(prior)==len(old)==len(regular)==196 and
            Counter(r["task"] for r in regular)==NOMINAL and
            Counter(r["coverage"] for r in regular)==dict(sparse=50,trajectory=146),
            "regular scope mismatch")
    require(len(presets)==240 and all(r["group"]=="preset" and r["task"]=="recog/07" for r in presets)
            and len(set(r["look"] for r in presets))==12,"changed presets")
    for r in regular:
        k=(r["task"],r["policy"],r["scene"])
        a=prior.pop(k)
        require(str(bool(int(r["success"])))==a["success"] and r["steps"]==a["steps"]
                and r["source"]==a["source"] and int(a["train_seed"])==0, "historical mismatch "+str(k))
    for r in regular+presets:
        check_source(x,r)
    rows=[table([r for r in regular if r["task"]==k],"nominal","default") for k in NOMINAL]
    rows.append(table(presets,"preset","total"))
    for k in ("family","look"):
        for item in sorted(set(r[k] for r in presets)):
            rows.append(table([r for r in presets if r[k]==item],"preset_"+k,item))
    out.mkdir(parents=True,exist_ok=False)
    export(out/"public_tasks.csv",rows)
    write(out/"census.json",dict(source_sha256=sha(__file__),prior=sha(original),
          inventory=sha(inventory/"inventory.csv"),presets=sha(inventory/"presets.csv"),
          nominal=len(regular),nominal_success=sum(int(r["success"]) for r in regular),
          preset_only=len(presets),preset_success=sum(int(r["success"]) for r in presets),
          table=sha(out/"public_tasks.csv")))
    for item in rows[:7]:
        print(item["cohort"],item["task"],item["success"],"/",item["total"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("x","inventory","out"):
        p.add_argument("--"+k,type=Path,required=True)
    census(**vars(p.parse_args()))
