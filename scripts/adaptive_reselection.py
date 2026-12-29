"""Separate a first selection issued after rejection from a later physical choice.

Use only existing physical events. No new segmentation or threshold. Preserve
the locked whole-episode choice even if a later attempt changes its identity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

from adaptive_live import bit, check, rows, table
from adaptive_publication import md

MODES = ("NF","Full","V")
CAPS = ("cap_smooth","cap_horizontal","cap_crosshatch")
TARGET = CAPS[1]
IDENTITY = ("queue","scene","seed","mode")


def identity(row):
    return tuple(row[k] for k in IDENTITY)


def input_lifts(run, episodes):
    """Use first lifts for each object over the whole trial, not a probe-local lift."""
    result = []
    for row in episodes:
        q, scene, seed, mode = identity(row)
        check(q in ("T1","T2") and mode in MODES and scene.isdecimal() and seed in "012" and len(seed)==1,
              "unsafe episode name")
        path = run/"media"/"recog07"/f"{mode}_s{seed}"/scene/"score.json"
        check(path.resolve()==path, "indirect score")
        payload = path.read_bytes()
        check(hashlib.sha256(payload).hexdigest() == row["score_sha256"], "score digest")
        score = json.loads(payload)
        e = score["episode"]
        check((e["group"], str(e["scene"]), str(e["seed"]), e["mode"])==identity(row), "trial identity")
        lifts = {item["cap"]:item["lift_i"] for item in score["objects"]}
        check(len(score["objects"]) == 3 and set(lifts)==set(CAPS), "cap identity")
        result.append({k:row[k] for k in (*IDENTITY,"score_sha256")} | lifts)
    return result


def first(candidates, ambiguous, start):
    remaining = [(t,c) for t,c in candidates if t >= start]
    if not remaining:
        return ("unknown" if any(s >= start for s in ambiguous) else "none"), None
    t = min(v[0] for v in remaining)
    at = {obj for time,obj in remaining if time==t}
    if len(at)!=1 or any(start <= k <= t+1 for k in ambiguous):
        return "unknown", None
    return at.pop(), t


def event_record(row, contacts, objects):
    check(row["score_sha256"]==objects["score_sha256"] and len(contacts)==int(row["probes"]), "event inputs")
    check(objects[TARGET]==row["target_lift_i"], "target clock")
    candidates = [(int(objects[k])-1,k) for k in CAPS if objects[k]]
    candidates += [(int(e["attempt_t"]),e["cap"]) for e in contacts if e["attempt_t"]]
    ambiguous = [int(e["start_i"]) for e in contacts if bit(e["ambiguous"])]
    name, initial = first(candidates, ambiguous, 0)
    check(name==row["selection"] and (str(initial) if initial is not None else "")==row["selection_t"],
          "whole-trial selection disagrees")
    ordered = sorted(contacts, key=lambda e:int(e["event"]))
    e = next((x for x in ordered if x["rejection"]=="1"),None)
    check((e["withdrawal_confirm_i"] if e else "")==row["first_rejection_confirm_i"], "withdrawal clock")
    if not e:
        return None
    confirmed = int(e["withdrawal_confirm_i"])
    cap, when = first(candidates, ambiguous, confirmed)
    planned = None if when is None else 4*(when//4)
    global_request = None if initial is None else 4*(initial//4)
    return dict(**{k:row[k] for k in IDENTITY}, rejected=e["cap"], confirm_state=confirmed,
                global_selection=name, global_request=global_request,
                global_issued_after=global_request is not None and global_request>=confirmed,
                later_choice=cap, later_command=when, later_request=planned,
                request_is_earlier=None if planned is None else planned<confirmed,
                different_object=None if when is None else cap != e["cap"],
                correct=None if when is None else cap==TARGET, success=bit(row["success"]))


def digest_cases(cases, left, right):
    """Use only keys in the paired set, and keep both disagreement directions."""
    groups = [("all",cases),
              ("only_NF",[r for r in cases if bit(r[0]["success"]) and not bit(r[1]["success"])]),
              ("only_other",[r for r in cases if not bit(r[0]["success"]) and bit(r[1]["success"])])]
    for which, items in groups:
        for i,m in enumerate((left,right)):
            events = [item[i]["after"] for item in items if item[i]["after"]]
            known = [e for e in events if e["later_choice"]!="unknown"]
            used = [e for e in known if e["later_command"] is not None]
            yield dict(direction=which, mode=m, pairs=len(items), confirmed=len(events),
                       global_after=sum(e["global_issued_after"] for e in events),
                       eligible=len(known), unknown=len(events)-len(known), later=len(used),
                       correct=sum(e["correct"] for e in used),different=sum(e["different_object"] for e in used),
                       earlier_plan=sum(e["request_is_earlier"] for e in used))


def run(data, out, root=None, lifts=None):
    episodes = [r for r in rows(data/"episodes.csv") if r["queue"] in ("T1","T2") and r["mode"] in MODES]
    check(len({identity(e) for e in episodes})==len(episodes), "duplicate")
    by_key = defaultdict(list)
    plain = data/"contacts.csv"
    with (plain.open(encoding="utf8") if plain.is_file() else
          gzip.open(data/"contacts.csv.gz", "rt",encoding="utf8")) as f:
        for r in csv.DictReader(f):
            if r["mode"] in MODES:
                by_key[identity(r)].append(r)
    out.mkdir(parents=True, exist_ok=False)
    if root is not None:
        table(out/"object_lifts.csv", input_lifts(root.resolve(strict=True),episodes))
    else:
        table(out/"object_lifts.csv",rows(lifts))
    inputs = rows(out/"object_lifts.csv")
    clocks = {identity(r):r for r in inputs}
    check(len(inputs)==len(episodes)==len(clocks),"incomplete lift records")
    after,paired = [], defaultdict(dict)
    for row in episodes:
        key = identity(row)
        event = event_record(row, by_key[key], clocks[key])
        if event:
            after.append(event)
        paired[key[:3]][key[-1]] = dict(row,after=event)
    summary = []
    for q in ("T2","T1"):
        for m in ("Full","V"):
            cases = [(a["NF"],a[m]) for k,a in paired.items() if k[0]==q and "NF" in a and m in a]
            summary.extend(dict(queue=q, contrast="NF-"+m,**r) for r in digest_cases(cases,"NF",m))
    table(out/"after_rejection.csv",after)
    table(out/"summary.csv",summary)
    def cell(n,d):
        return f"{n}/{d}" if d else "N/A"
    body = md(["组别","配对","策略","首选请求在放弃后","后续明确选择","其中改选其他对象","其中选对","请求更早","未知"],
              [[r["queue"],r["contrast"],r["mode"],cell(r["global_after"],r["confirmed"]),
                cell(r["later"],r["eligible"]),cell(r["different"],r["later"]),cell(r["correct"],r["later"]),
                r["earlier_plan"],r["unknown"]] for r in summary if r["direction"]=="all"])
    (out/"README.md").write_text(
        "# 首次正确放弃后的选择\n\n仅使用同场景同种子的双边有效键。首选请求列沿用全程首次明确选择的发令时钟，分母为确认过放弃的回合。"
        "后续明确选择列从首次正确放弃确认状态起，查找已有闭夹牵引指令或物体首次根部提起对应的指令，允许此前已经选过一次。"
        "分母排除无法判定的回合。其后两列在这些有明确后续证据的回合中分别统计改选其他对象及选对目标。"
        "同一次提拉可能来自放弃确认前发出的动作块，单列这种情况，不能归为放弃后的新决策。"
        "每个物体的提起时刻取全程首次达到判据的状态，指令比该状态早一步。"
        "后续牵引仍计入，探查片段内重复达到提起条件不另计。"
        "统计仅描述所记录的行为，不覆盖官方成败或原有首选定义。\n\n"+body+
        "\n\n[逐场确认和指令时刻](after_rejection.csv) · [按成功分歧方向](summary.csv) · "
        "[物体根部首次提起时钟](object_lifts.csv)\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run",type=Path)
    group.add_argument("--lifts",type=Path)
    opts=parser.parse_args()
    run(opts.data,opts.out,root=opts.run,lifts=opts.lifts)
