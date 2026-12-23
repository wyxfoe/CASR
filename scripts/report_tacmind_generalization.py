"""Recheck official Recog 07 looks in the same five development resets. No observation edits."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys

from report_tacmind_trials import task_report
from tacmind_rollout import MODES, SEEDS, checksum, require

TASK = "recog/07"
REVISION = "c32136505ccd13ff919e7bb9623d27617e1466b2"
ORDER = ["lighting_warm", "camera_left", "scale_085", "lighting_cool", "camera_high", "scale_090", "lighting_night", "camera_right", "lighting_fluorescent", "camera_low", "camera_far_110", "camera_far_120"]


def aggregate(rows):
    groups = defaultdict(list)
    used = set()
    for r in rows:
        ident = (r["look"], r["mode"], r["scene"])
        require(ident not in used and r["scene"] in SEEDS and r["mode"] in MODES, "repeated or invalid episode")
        used.add(ident)
        groups["preset", r["look"], r["mode"]].append(r)
        if r["look"] != "nominal":
            groups["family", r["family"], r["mode"]].append(r)
            groups["all", "official_presets", r["mode"]].append(r)
    totals = []
    for (unit, name, mode), rr in groups.items():
        n = len(rr)
        k = sum(x["success"] for x in rr)
        by_scene = {s: sum(x["success"] for x in rr if x["scene"] == s) for s in SEEDS}
        p = sum(x["nominal_success"] for x in rr)
        require(n == len(SEEDS)*len({x["look"] for x in rr}) and set(by_scene) == {x["scene"] for x in rr},
                "partial group")
        totals.append(dict(unit=unit, name=name, mode=mode, scenes=len(by_scene),
                           n=n, successes=k, rate=k/n, paired_nominal_rate=p/n, delta_pp=100*(k-p)/n,
                           lost=sum(x["nominal_success"] and not x["success"] for x in rr),
                           gained=sum(x["success"] and not x["nominal_success"] for x in rr)))
    return totals


def report(root, runs):
    upstream = root/"TacMind"
    rev = subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    require(rev == REVISION, "different release")
    sys.path.insert(0, str(upstream.resolve()))
    from benchmark.scene.perturbations import catalog_robustness_looks
    presets = dict(catalog_robustness_looks())
    require(set(presets) == set(ORDER) and len(ORDER)==12, "expected the official catalog")
    nominal = task_report(root,"devrecog07fma",TASK)
    all_results = {"nominal":nominal}
    for run in runs:
        require(Path(run).name == run and run.startswith("std07_"), "expected staged run name")
        plan = json.loads((root/"l20"/run/"plan.json").read_text())[TASK]
        look = plan["look"]
        require(look in presets and look not in all_results and plan["preset"] == presets[look].to_dict(),
                "changed or repeated look")
        all_results[look] = task_report(root,run,TASK,look=look)
    rows = []
    for name, x in all_results.items():
        family = "nominal" if name == "nominal" else presets[name].kinds[0]
        require(x["plan"]["max_steps"]==nominal["plan"]["max_steps"], "changed budget")
        for mode in MODES:
            item = x["trials"][mode]
            ref = nominal["trials"][mode]
            require(item["checkpoint_sha256"]==ref["checkpoint_sha256"], "changed policy")
            for i, (e, n) in enumerate(zip(item["episodes"],ref["episodes"])):
                require(e["seed"] == n["seed"] == SEEDS[i], "unpaired scene")
                rows.append(dict(task=TASK,look=name,family=family,mode=mode,scene=e["seed"],train_seed=0,
                                 success=e["success"],nominal_success=n["success"],steps=e["steps"],
                                 reason=e["reason"],elapsed_s=e["elapsed_seconds"],run=x["source"],
                                 sha256=item["results_sha256"]))
    return dict(stage="development",task=TASK,revision=rev,seeds=SEEDS,groups=aggregate(rows),episodes=rows,
                presets=len(all_results)-1,missing=[x for x in ORDER if x not in all_results],
                catalog_sha256=checksum(upstream/"benchmark/scene/perturbations.py"),runs=all_results,
                note="Five repeated scene seeds. Counts under different presets are not independent. "
                     "All settings are applied in the official scene builder, before observations exist.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/bench_dev_20261221"))
    p.add_argument("--runs", nargs="+", default=["std07_"+k+"_a" for k in ORDER])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = report(a.root,a.runs)
    a.out.mkdir(exist_ok=False, parents=True)
    for key in ("groups","episodes"):
        with (a.out/(key+".csv")).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[key][0]))
            w.writeheader()
            w.writerows(data[key])
    with (a.out/"results.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    print("Verified",data["presets"],"official looks, missing",data["missing"])
    for r in data["groups"]:
        if r["unit"] != "preset":
            print(r["name"],r["mode"],r["successes"],r["n"],round(r["delta_pp"],2))


if __name__=="__main__":
    main()
