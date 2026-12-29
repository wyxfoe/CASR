"""Validate a private NF table and stage a new FR3 table without changing the supplied files."""

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

from .common import ADAPTIVE, NA, PENDING, TASKS, check, read, release, verify_inputs, write
from .fr3 import LABEL, rmse

TEMPLATE = (
    "task subtask split train_seed seed_count model_version mode weight_id sample_count sample_unit metric "
    "value unit aggregation hardware source label horizon granularity record_id draws sse sse_unit element_count"
).split()

UNITS = {"joint_rmse": {"rad": 1000, "mrad": 1}, "gripper_rmse": {"fraction": 1}}
SQUARES = {"rad": "rad2", "mrad": "mrad2", "fraction": "fraction2"}
SAFE_TEXT = re.compile(r"[\w][\w .()+-]{0,127}")


def number(text):
    try:
        value = float(text)
    except ValueError:
        raise ValueError("not_numeric") from None
    check(math.isfinite(value) and value >= 0, "nonfinite_or_negative")
    return value


def positive(text):
    check(text.isascii() and text.isdecimal() and len(text) <= 15 and int(text) > 0, "bad_count")
    return int(text)


def validate_row(r, windows):
    """Check comparability without guessing a seed, device, label, denominator or coverage."""
    for k in TEMPLATE:
        if k not in ("value", "sse"):
            check(not r[k] or (SAFE_TEXT.fullmatch(r[k]) and ".." not in r[k]), "use_safe_identifiers")
    check(r["source"], "missing_source")
    check(r["mode"] == "NF" and r["model_version"] == "adaptive_v1", "model_mismatch")
    check(r["task"].lower() == "fr3" and r["subtask"].lower() in TASKS, "separate_task_or_subtask")
    check(r["split"] == "val", "split_mismatch")
    check(r["label"] == LABEL and r["horizon"] == "16", "label_or_horizon_mismatch")
    check(r["sample_unit"] == "window" and r["draws"] == "4", "sample_unit_or_draws_mismatch")
    metric, unit = r["metric"], r["unit"]
    check(metric in UNITS and unit in UNITS[metric], "metric_or_unit_mismatch")
    grain, seed = r["granularity"], r["train_seed"]
    check(grain in ("summary", "seed", "trajectory"), "unknown_granularity")
    if grain == "summary":
        check(seed in ("", "all"), "summary_seed_conflict")
        nseeds = positive(r["seed_count"]) if r["seed_count"] else None
    else:
        check(seed.isascii() and seed.isdecimal() and str(int(seed)) == seed, "missing_or_invalid_seed")
        check(r["seed_count"] in ("", "1"), "seed_count_conflict")
        nseeds = 1
    n = positive(r["sample_count"])
    if grain == "trajectory":
        check(windows.get(r["record_id"]) == n, "trajectory_or_window_mismatch")
    else:
        check(n == sum(windows.values()), "window_count_mismatch")
    check(r["aggregation"] in ("micro_sse", "reported_micro"), "aggregation_mismatch")
    scale = UNITS[metric][unit]
    value = number(r["value"]) * scale if r["value"] else None
    sse = count = None
    if any(r[k] for k in ("sse", "sse_unit", "element_count")):
        count = positive(r["element_count"])
        check(nseeds and count == n*nseeds*4*16*(7 if metric == "joint_rmse" else 1),
              "element_count_mismatch")
        check(r["sse_unit"] == SQUARES[unit], "sse_unit_mismatch")
        sse = number(r["sse"]) / (1e6 if unit == "mrad" else 1)
        measured = rmse(sse, count, 1000 if metric == "joint_rmse" else 1)
        check(value is None or math.isclose(value, measured, abs_tol=1e-9, rel_tol=1e-7),
              "reported_rmse_disagrees_with_sse")
        value = measured
    else:
        check(grain != "trajectory" and r["aggregation"] == "reported_micro" and value is not None,
              "missing_sse_or_summary")
    check(math.isfinite(value), "nonfinite_rmse")
    return dict(value=value, sse=sse, count=count, seeds=nseeds)


def merge_group(entries, windows):
    """Combine disjoint trajectories only when every denominator is available."""
    first = entries[0][1]
    for field in ("granularity", "weight_id", "hardware", "draws", "aggregation"):
        check(len({r[field] for _, r, _ in entries}) == 1, f"conflicting_{field}")
    check(len({v["seeds"] for _, _, v in entries}) == 1, "conflicting_seed_counts")
    nseeds = entries[0][2]["seeds"]
    result = dict(task="FR3", subtask=first["subtask"].lower(), split="val", label=LABEL, horizon=16,
                  windows=sum(windows.values()), cohort="user_nf", model_version="adaptive_v1", mode="NF",
                  hardware=first["hardware"], weight_id=first["weight_id"], seed=first["train_seed"] or None,
                  seeds=nseeds, seed_windows=sum(windows.values())*nseeds if nseeds else None, draws=4,
                  source="|".join(sorted({r["source"] for _, r, _ in entries})),
                  granularity=first["granularity"], aggregation=first["aggregation"])
    supplied_sse = []
    for metric, prefix, output, scale in (("joint_rmse", "joint", "joint_rmse_mrad", 1000),
                                         ("gripper_rmse", "gripper", "gripper_rmse", 1)):
        cells = [(r, v) for _, r, v in entries if r["metric"] == metric]
        if not cells:
            continue
        if first["granularity"] == "trajectory":
            keys = {r["record_id"] for r, _ in cells}
            check(len(keys) == len(cells), "duplicate_trajectory")
            check(keys == windows.keys(), "incomplete_trajectory_grid")
            result["episodes"] = len(keys)
        else:
            check(len(cells) == 1, "duplicate_summary_or_seed")
        result[prefix + "_unit"] = "mrad" if scale == 1000 else "fraction"
        complete = all(v["sse"] is not None for _, v in cells)
        supplied_sse.append(complete)
        if complete:
            sse = math.fsum(v["sse"] for _, v in cells)
            count = sum(v["count"] for _, v in cells)
            result["joint_sse_rad2" if scale == 1000 else "gripper_sse"] = sse
            result[prefix + "_n"] = count
            result[output] = rmse(sse, count, scale)
        else:
            result[output] = cells[0][1]["value"]
    result["status"] = "user_sse_checked" if all(supplied_sse) else "user_reported_summary"
    return result


def stage(results, source, baseline, out):
    verify_inputs(results)
    base = read(baseline)
    check(base and not any(r["mode"] == "NF" and r["status"] != "not_evaluated_in_F1" for r in base),
          "use a baseline without prior NF imports")
    windows = defaultdict(dict)
    for e in read(results / ADAPTIVE / "data/fr3_demo.csv"):
        if e["mode"] == "V" and e["seed"] == "0":
            windows[e["task"]][f"ep{int(e['episode']):03d}"] = int(e["windows"])
    raw = read(source)
    groups = defaultdict(list)
    conflicts, accepted, merged = [], [], []
    for line, supplied in enumerate(raw, 2):
        check(supplied.keys() <= set(TEMPLATE), "unrecognized columns")
        r = {k: supplied.get(k, "").strip() for k in TEMPLATE}
        r = {k: "" if v == NA else v for k, v in r.items()}
        key = (r["subtask"].lower(), r["train_seed"] or "all")
        try:
            v = validate_row(r, windows[key[0]])
        except ValueError as exc:
            conflicts.append(dict(line=line, reason=str(exc)))
        else:
            groups[key].append((line, r, v))
    for (task, _), entries in sorted(groups.items()):
        try:
            merged.append(merge_group(entries, windows[task]))
        except ValueError as exc:
            conflicts.extend(dict(line=line, reason=str(exc)) for line, _, _ in entries)
        else:
            accepted.extend(r for _, r, _ in entries)
    status = "needs_review" if conflicts else "staged_private" if merged else PENDING
    meta = dict(status=status, supplied=len(raw), accepted=len(accepted), quarantined=len(conflicts),
                merged=len(merged))
    out.mkdir(parents=True, exist_ok=False)
    write(out / "fr3_results.csv", base + merged)
    write(out / "nf_user_records.csv", accepted, TEMPLATE, missing="")
    write(out / "nf_user_conflicts.csv", sorted(conflicts, key=lambda r: r["line"]), ("line", "reason"))
    write(out / "nf_user_status.csv", [meta])
    release(out, meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("docs/results"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = stage(args.results, args.input, args.baseline, args.out)
    print(report)
    if report["quarantined"]:
        raise SystemExit(2)
