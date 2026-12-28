"""Reproduce the two development tables with CPU-only independent scorers.

Examples from the repository root:
    python scripts/report_vt_baselines.py --runs runs --out /new/history
    python scripts/report_vt_baselines.py --runs runs --batch runs/vt_baselines_<timestamp> --out /new/full

Omitting --batch explicitly selects only the archived cohorts. With --batch all relevant
weights and scenes are mandatory. Use --table uni or --table fr3 to verify each separately.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_vt_baselines_common import POLICIES, TASKS, require, sha, write_csv
from scripts.report_vt_baselines_fr3 import fr3
from scripts.report_vt_baselines_uni import CHOICE, ORDER, uni


def table1(scores):
    # Do not pool across devices or silently substitute one training protocol for another.
    devices = {"H200": "A", "RTX 5090": "B", "H20": "C"}
    rows = {}
    for v in scores:
        cohort = v["device_panel"]
        key = (devices[cohort], cohort, v["method"], v["slots"])
        cell = rows.setdefault(key, dict(panel=devices[cohort], device=cohort,
                                         method=v["method"], slots=v["slots"]))
        require(v["task"] not in cell, "Duplicate device / method / slot / task")
        cell[v["task"]] = v["joint_mrad"]
    values = sorted(rows.values(), key=lambda r: (r["panel"], r["slots"] == "Avg", ORDER.index(r["method"])))
    require(all(all(task in r for task in TASKS) for r in values), "Incomplete FR3 cell")
    return [dict(panel=r["panel"], device=r["device"], method=r["method"], slots=r["slots"],
                 **{t+"_mrad": r[t] for t in TASKS}) for r in values]


def table2(scores):
    values = sorted(scores, key=lambda r: ORDER.index(r["method"]))
    return [dict(method=r["method"], success=r["success"], total=r["total"],
                 success_pct=r["success"]*100/r["total"],
                 rough=r["rough_success"], rough_n=r["rough_n"], plain=r["plain_success"], plain_n=r["plain_n"],
                 balanced_first_pct=r["balanced_first"]*100, continuous=r["strict_all"],
                 median_mae_mrad=r["mae_median_mrad"]) for r in values]


def paired_scenes(rows):
    keys = {(v["method"], v["scene"]): v for v in rows}
    require(len(keys) == len(rows), "Duplicated scene")
    comparisons = [("CASR", "Parallel"), ("CASR", "Vision")]
    for method in POLICIES.values():
        if (method, 8800) in keys:
            comparisons.append((method, method.replace("Tactile", "RGB")))
    pairs = []
    for a, b in comparisons:
        for scene, choice in CHOICE.items():
            u, v = keys[a, scene], keys[b, scene]
            delta = {f"delta_{k}": u[k]-v[k] for k in ("success", "first_correct", "all_mae")}
            def displacement(k, indices):
                return [(u[f"reset_{k}_{i}"] - v[f"reset_{k}_{i}"])*1000 for i in indices]
            poses = {"reset_"+k+"_mm": math.hypot(*displacement(k, range(3)))
                     for k in ("item", "orange", "green")}
            pairs.append(dict(method_a=a, method_b=b, scene=scene, choice=choice,
                              plan_a=u["plan_direction"], plan_b=v["plan_direction"],
                              max_arm_reset_mrad=max(map(abs, displacement("q", range(7)))),
                              first_finger_reset_mm=abs(displacement("q", [7])[0]), **poses,
                              first_a=u["first_pad"], first_b=v["first_pad"],
                              success_a=u["success"], success_b=v["success"], **delta))
    return pairs


def paper(number, rows):
    """Formatted display always comes from the unrounded CSV fields."""
    if number == 1:
        caption = "FR3 validation. Seven-joint RMSE over 16 future command targets (mrad, lower is better)."
        label = "fr3-vt"
        header = ["Panel", "Method", "Slots"] + [task.title() for task in TASKS]
        body = [[r["panel"]+" / "+r["device"], r["method"], r["slots"],
                 *(f"{r[t+'_mrad']:.3f}" for t in TASKS)] for r in rows]
        notes = [
            "Each cell pools squared errors over validation windows, 16 steps, seven joints and three training "
            "seeds before taking the square root. Cap, Draw, Dispense and Gauze have 4057, 2890, 1735 and 1321 "
            "windows from 22, 22, 22 and 21 trajectories, respectively.",
            "Full retains two contextual video slots. Avg averages the slots and duplicates the mean at each "
            "camera and patch. The H20 and RTX 5090 panels use separate training runs. "
            "Cross-panel differences are descriptive.",
        ]
        if any(r["device"] == "H200" for r in rows):
            notes.append("Native uses two RGB views, two finger images and proprioception. ACT is deterministic. "
                         "DP and flow matching use four fixed draws per window. The FR3 DP horizon starts at "
                         "the first future command. It contains all 16 future commands.")
        alignment = "lllrrrr"
    else:
        caption = "UniVTAC Grasp Classify. Official development outcomes after the native pre-grasp."
        label = "univtac-vt"
        header = ["Method", "Success", "Rough", "Plain", "Bal. first", "Continuous", "MAE"]
        body = [[r["method"], f"{r['success']}/{r['total']}", f"{r['rough']}/{r['rough_n']}",
                 f"{r['plain']}/{r['plain_n']}", f"{r['balanced_first_pct']:.1f}%",
                 f"{r['continuous']}/{r['total']}" if r["continuous"] is not None else "N/A",
                 f"{r['median_mae_mrad']:.3f}"] for r in rows]
        notes = [
            "Training seed 0, development scenes 8800 to 8804. Rough and Plain count official successes. "
            "Bal. first averages the two class rates for reaching the correct pad first under the full pose "
            "predicate. Non-arrivals count as misses. A later correction can still yield official success.",
            "Continuous counts episodes meeting the frozen whole-trajectory limits. MAE is the median "
            "episode mean absolute error between the seven arm targets and the next measured joints (mrad). "
            "The control rate is 60 Hz with an eight-command prefix. DP starts at output index 1. "
            "Scene identifiers match across methods but pre-grasp joint states can differ.",
            "RGB denotes two RGB views plus proprioception. Vision, Parallel and CASR use the S3 state input.",
            "Continuity requires second-boundary rewrite, command jump and second-block MAE at most 20, 25 "
            "and 1 mrad. Whole-episode limits on maximum rewrite, maximum jump, maximum step MAE and mean "
            "MAE are 50, 50, 5 and 1.1 mrad.",

        ]
        if any(r["method"] in POLICIES.values() for r in rows):
            notes.append("Tactile variants add both finger images. ACT uses separate finger backbones. "
                         "DP retains the shared image encoder and adds ordered conditioning features.")
        alignment = "lrrrrrr"
    md = [f"## Table {number}. {caption}", "", "| " + " | ".join(header) + " |",
          "|" + "|".join("---:" if k == "r" else "---" for k in alignment) + "|"]
    md.extend("| " + " | ".join(vals) + " |" for vals in body)
    md += ["", *["- " + s for s in notes], ""]
    tex = [r"% Requires \usepackage{booktabs}", r"\begin{table*}[t]", r"\centering", r"\small",
           r"\caption{" + caption + "}", r"\label{tab:" + label + "}", r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{" + alignment + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, line in enumerate(body):
        if i and number == 1 and line[0] != body[i-1][0]:
            tex.append(r"\midrule")
        tex.append(" & ".join(line).replace("%", r"\%") + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
            r"\begin{minipage}{0.97\linewidth}\footnotesize", " ".join(notes),
            r"\end{minipage}", r"\end{table*}", ""]
    return "\n".join(md), "\n".join(tex)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--batch", type=Path, help="Independent VT experiment directory directly under runs")
    p.add_argument("--data", type=Path, help="Parent of lt_lerobot_v21 and long_lerobot_v21")
    p.add_argument("--table", choices=("fr3", "uni", "both"), default="both")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    runs = a.runs.resolve()
    batch = a.batch.resolve() if a.batch else None
    if batch:
        require(batch.parent == runs and batch.name.startswith("vt_baselines_"), "Wrong VT experiment path")
    require(not a.out.exists(), "Choose a new output directory")
    records = {}
    if a.table in ("fr3", "both"):
        records.update(fr3(runs, a.data or runs.parents[1], batch))
        records["table1"] = table1(records["fr3_summary"])
        require(len(records["fr3_training"]) == (120 if batch else 96), "Wrong FR3 cohort")
    if a.table in ("uni", "both"):
        records.update(uni(runs, batch))
        records["uni_pairs"] = paired_scenes(records["uni_scenes"])
        records["table2"] = table2(records["uni_summary"])
        require(len(records["uni_scenes"]) == (35 if batch else 25), "Wrong UniVTAC cohort")
    a.out.mkdir(parents=True, exist_ok=False)
    for name, rows in records.items():
        write_csv(a.out / (name+".csv"), rows)
        if name in ("table1", "table2"):
            md, tex = paper(int(name[-1]), rows)
            (a.out / (name+".md")).write_text(md, encoding="utf-8")
            (a.out / (name+".tex")).write_text(tex, encoding="utf-8")
            print(md)
    report = dict(cohort=batch.name if batch else "history_only", table=a.table,
                  counts={k: len(v) for k, v in records.items()},
                  sha256={p.name: sha(p) for p in sorted(a.out.iterdir())},
                  code={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("report_vt_baselines*.py"))},
                  resampling="2000 crossed paired draws of whole validation trajectories and training seeds, "
                             "seed 20261217. Positive gain means lower error for method A. Unadjusted 95% intervals.")
    (a.out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
