"""Assemble C's separate ledgers and compact report tables from verified CPU inputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

import ovtm_audit_caps as caps
import ovtm_audit_insert as insert
import ovtm_audit_sort as sort
from ovtm_audit_inventory import roster
from ovtm_audit_io import (CAP, DEV, FM, FM_DATA, ID, PLUG, SORT, TASKS, at, check, first,
                           identity, index, read, rows, sha, write)
from ovtm_audit_reference import reference

COMMON = """success stage coverage steps duration_s cue_s cue event_s event alternative reference_scope controls
control_n control_same_cue_n phase anchor_s reached_s fastest_ref_s slowest_ref_s still_missing_at_s first_clip_s clip_n clip_s peak_excess peak_raw peak_clip_s longest_clip_s
tiny_le_0p0001_n first_gt_0p1_s excess_gt_0p1_n longest_gt_0p1_s first_arm_clip_s arm_clip_n
first_raw_grip_oor_t first_raw_arm_oor_t first_current_oor_t first_arm_oor_t first_finger_oor_t
first_finger_gt5_t finger_z_max rewrite_gt50_t rewrite_peak_mrad jump_gt50_t arm_post_over_demo_t
arm_post_mae_mrad arm_post_peak_mae_mrad finger_post_mae_mm source source_sha256 trajectory_sha256 video""".split()

DETAIL = """label target grasp_s lift_s open_050_s observed_open_s drift_3_s first_one_off_s first_both_empty_s both_off_s
z_at_loss_mm loss_xy_to_goal_mm post_mae_window_mm
cmd_away_s first_side_wrong_s first_plate_s first_plate_correct ready_s first_ready_end_s first_ready_break
placed_at_end cmd_ready_margin_mm cmd_above_gate_longest_s min_retract_shortfall_mm raw_approach_cap raw_approach_s first_touched first_touch_s
target_touch_s contact_n last_touch_s remaining_after_touch_s bilateral_gel_s target_bilateral_s
pull_sent_s pull_actual_s predicted_pull_n open_withdraw_s max_rise_mm max_bottom_rise_mm bottom_15mm_s first_lifted first_lift_s
remaining_after_lift_s target_50mm_progress_s target_xy_18_s open_after_lift_s target_loss_s
target_xy_min_mm tip_30_s final_tilt_deg final_bottom_mm goal_geometry_s goal_release_s stable_s final_radial_mm final_axial_mm final_angle_deg
raw_diff10_t plug_diff10_t near_t near_radial_mm near_axial_mm local3_t local10_t
fine_sustained_empty_s first_no_load_t""".split()

SIGNALS = """first_current_oor_t first_arm_oor_t first_finger_oor_t first_finger_gt5_t
first_raw_arm_oor_t first_raw_grip_oor_t rewrite_gt50_t jump_gt50_t arm_post_over_demo_t""".split()


def stages(records):
    """Check the independent per-policy reconstruction against all six relevant historical tasks."""
    old = index([x for x in rows(DEV/"stage_summary.csv") if x["task"] in TASKS], "task", "policy")
    nominal = [r for r in records if r["group"] == "nominal"]
    check(set(index(nominal, "task", "policy", "scene")) == roster(), "changed development denominator")
    check(set(old) == {(r["task"], r["policy"]) for r in nominal}, "historical stage keys")
    result = []
    for (t, p), expected in old.items():
        block = [r for r in nominal if (r["task"], r["policy"]) == (t, p)]
        def count(key):
            return sum(x.get(key) is not None for x in block)
        def yes(key):
            return sum(bool(x[key]) for x in block)
        metrics = dict(n=len(block), successes=yes("success"))
        if t in SORT:
            metrics.update(grasp=count("grasp_s"), lift=count("lift_s"), retention=yes("retained"),
                           correct_classification=yes("first_plate_correct"), correct_placement=yes("placed_at_end"))
        if t in CAP:
            metrics.update(grasp=count("first_lift_s"), effective_gel_contact=count("first_touch_s"),
                           target_gel_contact=count("target_touch_s"), correct_choice=yes("first_correct"),
                           wrong_choice=yes("first_wrong"), stable_correct_placement=count("stable_s"))
            waits = [r["first_lift_s"]-r["first_touch_s"] for r in block if r["first_lift_s"] is not None
                     and r["first_touch_s"] is not None and r["first_lift_s"] >= r["first_touch_s"]]
            for key, values in (("contact_to_selection_s", waits), ("contact_events", [r["contact_n"] for r in block]),
                                ("distinct_caps_touched", [r["distinct"] for r in block])):
                metrics[key+"_n"] = len(values)
                if values:
                    metrics[key+"_median"] = np.median(values)
        for key, value in expected.items():
            if key not in ("task", "policy"):
                check((not value and key not in metrics) or (value and key in metrics and
                      np.isclose(metrics[key], float(value), atol=1e-7)), (t, p, key, value, metrics))
        result.append(dict(task=t, policy=p, **metrics, full=sum(r["coverage"] == "trajectory" for r in block)))
    return result


def boundary(records):
    lookup = index(records, *ID)
    checked = 0
    for h in rows(FM_DATA/"per_episode.csv"):
        if h["task"] not in TASKS or h["policy"] == "expert":
            continue
        r = lookup[h["group"], h["task"], h["policy"], int(h["scene"])]
        for key, new in (("first_request_finger_lag_gt5_t", "first_finger_gt5_t"),
                         ("first_rewrite_gt50_t", "rewrite_gt50_t"), ("first_jump_gt50_t", "jump_gt50_t"),
                         ("all_mae_mrad", "arm_post_mae_mrad"), ("peak_requested_finger_lag_z", "finger_z_max")):
            check((not h[key] and r[new] is None) or
                  (h[key] and r[new] is not None and np.isclose(r[new], float(h[key]), rtol=1e-6, atol=1e-5)),
                  (identity(r), key))
        checked += 1
    check(checked == 158, checked)


def clues(r):
    """Extract comparable observable patterns, including those also found in successes."""
    out = {}
    def add(code, when, valid=True):
        if valid and when is not None:
            out[code] = when
    if r["task"] in SORT:
        limit = r["first_plate_s"] if r["first_plate_s"] is not None else np.inf
        add("open_before_plate", r.get("open_050_s"), (r.get("open_050_s") or np.inf) < limit)
        add("one_off_before_plate", r["first_one_off_s"], (r["first_one_off_s"] or np.inf) < limit)
        add("cmd_away", r["cmd_away_s"])
        add("travel_away", r["first_side_wrong_s"])
        add("clear_before_lift", r["clear_after_grasp_s"],
            r["lift_s"] is None or (r["clear_after_grasp_s"] or np.inf) < r["lift_s"])
        add("ready_break", r["first_ready_end_s"])
        add("retract_command", r["cmd_above_gate_s"])
    elif r["task"] in CAP:
        add("raw_first_approach_other", r["raw_approach_s"], r["raw_approach_cap"] != caps.TARGET)
        add("touch_other_first", r["first_touch_s"], r["first_touched"] != caps.TARGET)
        add("open_withdraw", r["open_withdraw_s"])
        add("first_bilateral", r["bilateral_gel_s"])
        add("first_touch", r["first_touch_s"])
        add("close", r["first_closure_s"])
        add("correct_lift", r["target_lift_s"])
        add("correct_lift_without_bilateral", r["target_lift_s"],
            r["target_bilateral_s"] is None or (r["target_lift_s"] is not None
                                                and r["target_bilateral_s"] > r["target_lift_s"]))
        add("tip_30", r.get("tip_30_s"))
        add("opened_outside_xy", r.get("open_after_lift_s"), (r.get("xy_at_open_mm") or 0) > 18)
        add("loss_outside_xy", r.get("target_loss_s"), (r.get("xy_at_loss_mm") or 0) > 18)
        add("target_unloaded", r.get("target_loss_s"))
    elif r["coverage"] == "trajectory":
        add("raw_projected_gap_10mm", at(r.get("raw_diff10_t")))
        add("mesh_near_radial_miss", at(r.get("near_t")),
            (r.get("near_radial_mm") or 0) > (2 if r["task"] == PLUG[0] else 3))
    return out


def explain(r):
    """A prior observable cue and the later defining event are separate descriptive fields."""
    stage = r["stage"]
    if r["task"] in SORT:
        r["event"] = dict(success="official_success", wrong_plate_first="travel_away",
                          no_sustained_lift="clear_before_lift", lost_contact_outside_plate="both_off_outside",
                          no_transfer_to_plate="one_off_before_plate", placement_not_maintained="ready_break",
                          retract_gate="timeout_retract")[stage]
    if r["success"]:
        return None, None, None
    if r["coverage"] == "sparse":
        return None, None, "时序缺失，轨迹、跟踪、夹内运动均未决"
    patterns = clues(r)
    if stage == "lost_contact_outside_plate":
        keys, alt = ["open_before_plate", "one_off_before_plate"], "可能提前松指，也可能受载滑移或碰撞"
    elif stage in ("wrong_plate_first", "no_transfer_to_plate"):
        keys, alt = ["cmd_away", "travel_away", "one_off_before_plate"], "方向选错或运输途中失持，内部分类不可见"
    elif stage == "no_sustained_lift":
        keys, alt = ["clear_before_lift"], "抓取位置、闭合或提起路径未分离"
    elif stage == "placement_not_maintained":
        keys, alt = ["one_off_before_plate", "ready_break"], "接触扰动、释放姿态与回撤时机均可能"
    elif stage == "retract_gate":
        keys, alt = ["retract_command"], "目标短暂过门，实测未过，余量、时长与跟踪共同待查"
    elif stage == "wrong_cap_lifted":
        keys, alt = ["raw_first_approach_other", "touch_other_first"], "首次接近可为探索，不能据此断言识别机制"
    elif stage == "contact_no_lift":
        if r["pull_sent_s"] is None:
            alt = "未见持续闭合提拉，接触偏位或探索策略均可能"
        else:
            alt = "有提拉目标，需区分夹持几何、丢载及跟踪"
        keys = ["first_bilateral", "first_touch"]
    elif stage == "no_sustained_gel_contact":
        keys, alt = ["close"], "接近偏位、短触和未充分闭合未分离"
    elif stage == "target_lifted_no_verified_placement":
        if r["remaining_after_lift_s"] < 3:
            keys, alt = ["correct_lift"], "余时短，也可能运输或释放失败"
        else:
            keys = ["correct_lift_without_bilateral", "opened_outside_xy", "loss_outside_xy",
                    "target_unloaded", "correct_lift"]
            alt = "提起代理可能含翻倒，另查开指、落点和倾角"
    else:
        keys = ["raw_projected_gap_10mm", "mesh_near_radial_miss"]
        alt = "速度、路径及后续夹内运动并存，缺插头与插座间力"
    for key in keys:
        if key in patterns and patterns[key] <= r["event_s"]:
            return key, patterns[key], alt
    return r["event"], r["event_s"], alt


def phase_times(r):
    """Task-wide phase definition chosen by failed stage, not by a fitted distance threshold."""
    if r["task"] in SORT:
        if r["stage"] == "no_sustained_lift":
            return "grasp_to_lift", "grasp_s", "lift_s"
        if r["stage"] in ("placement_not_maintained", "retract_gate"):
            return "ready_to_success", "ready_s", "score_s"
        return "lift_to_correct_plate", "lift_s", "correct_plate_s"
    if r["task"] in CAP:
        if r["stage"] == "no_sustained_gel_contact":
            return "reset_to_touch", "reset_s", "first_touch_s"
        if r["stage"] in ("contact_no_lift", "wrong_cap_lifted"):
            return "touch_to_target_lift", "first_touch_s", "target_lift_s"
        return "target_lift_to_placement", "target_lift_s", "goal_geometry_s"
    return "mesh_near_to_score", "mesh_s", "score_s"


def comparison_window(r, pool):
    """A missing milestone is censored at episode end. Never extrapolate from a faster run."""
    name, start, stop = phase_times(r)
    def lookup(x, key):
        if key == "reset_s":
            return 0.
        if key == "score_s":
            return x["event_s"] if x["success"] else None
        if key == "correct_plate_s":
            return x["first_plate_s"] if x["first_plate_correct"] else None
        if key == "mesh_s":
            return at(x.get("near_t"))
        return x.get(key)
    anchor, reached = lookup(r, start), lookup(r, stop)
    if anchor is None:
        return {}
    waits = [lookup(x, stop)-lookup(x, start) for x in pool
             if lookup(x, start) is not None and lookup(x, stop) is not None]
    if not waits:
        return {}
    limit = anchor+max(waits)
    late = limit <= r["duration_s"]+1e-7 and (reached is None or reached > limit+1e-7)
    return dict(phase=name, anchor_s=anchor, reached_s=reached, fastest_ref_s=min(waits),
                slowest_ref_s=max(waits), still_missing_at_s=limit if late else None)


def annotate(records):
    for r in records:
        cue, when, alt = explain(r)
        r.update(cue=cue, cue_s=when, alternative=alt)
        if r["coverage"] != "trajectory" or r["success"]:
            continue
        options = [x for x in records if x["task"] == r["task"] and x["success"]]
        same = [x for x in options if x["scene"] == r["scene"]]
        pool = same or options
        r.update(reference_scope="same_scene" if same else "other_scene",
                 controls=" ".join(f"{x['policy']}@{x['scene']}" for x in pool), control_n=len(pool))
        r.update(comparison_window(r, pool))
        if cue in clues(r) and cue != "raw_projected_gap_10mm":
            r["control_same_cue_n"] = sum(cue in clues(x) for x in pool)
        check(r["event_s"] is not None and 0 <= when <= r["event_s"] <= r["duration_s"]+1e-6, identity(r))


def signal_summary(records):
    groups = defaultdict(list)
    for r in records:
        if r["coverage"] == "trajectory":
            role = "FM" if r["policy"] in FM else ("expert" if r["policy"] == "expert" else "external")
            groups[r["group"], r["task"], role, r["success"]].append(r)
    out = []
    for (group, t, role, ok), block in groups.items():
        hz = 60 if t in SORT else 20
        info = dict(group=group, task=t, role=role, success=ok, n=len(block))
        for key in SIGNALS+["first_clip_s", "first_gt_0p1_s"]:
            sub = [r for r in block if key in r and
                   (key != "rewrite_gt50_t" or r.get("rewrite_peak_mrad") is not None)]
            if not sub:
                continue
            seen = [r for r in sub if r.get(key) is not None]
            lab = key.removeprefix("first_")[:-2]
            info[lab+"_available"] = len(sub)
            info[lab+"_any"] = len(seen)
            # Signals based on the next observation are only known at the post boundary.
            def seconds(x):
                return (x[key]+(key == "arm_post_over_demo_t"))/hz if key.endswith("_t") else x[key]
            info[lab+"_before_event"] = sum(seconds(x) < x["event_s"]-1e-8 for x in seen)
            if not ok:
                info[lab+"_before_cue"] = sum(seconds(x) < x["cue_s"]-1e-8 for x in seen)
        out.append(info)
    return out


def presets_summary(records):
    summary = []
    for col in ("family", "look"):
        for name in sorted({r[col] for r in records}):
            block = [r for r in records if r[col] == name]
            counts = {p: sum(int(r["success"]) for r in block if r["policy"] == p) for p in FM}
            summary.append(dict(level=col, name=name, n=len(block), success=sum(counts.values()), **counts))
    return summary


def samples(records, traces):
    output = []
    for r in records:
        if r["coverage"] != "trajectory":
            continue
        d = traces[r["task"], r["policy"], r["scene"]]
        columns = {}
        for name, array in d.items():
            if array.ndim == 1:
                columns[name] = array
            else:
                check(array.shape == (r["steps"]+1, 3), (identity(r), name))
                for j, axis in enumerate("xyz"):
                    columns[name+"_"+axis] = array[:, j]
        for t in range(r["steps"]+1):
            output.append(dict(**identity(r), t=t, **{name: x[t] for name, x in columns.items()}))
    return output


def assemble(root, folder, out, plot):
    ledger_file = folder/"verified.json"
    sha(ledger_file, "2ac46418985ef0c39f6235d3e301f77fd1523b21eafa3b25fa294e4f4df8eee1")
    sha(folder/"presets.csv", "5c4534e3d8ec60264cfc917a5003036402e85256d5629b85acf99687d841bdda")
    sha(folder/"models.csv", "c98793f813c581c23b24a0788f5e92bf2950e3241381534f599dc6d60b7918b0")
    ledger = read(ledger_file)
    presets = rows(folder/"presets.csv")
    refs = reference(root)
    channels = []
    w, wt, windows = sort.analyze(root, ledger, refs, channels)
    c, ct, objects, contacts = caps.analyze(root, ledger, refs, channels)
    i, it, align = insert.analyze(root, ledger, refs, channels)
    records = w+c+i
    check(Counter(r["group"] for r in records) == dict(nominal=196, diagnostic_repeat=12, expert=4),
          "missing or extra identities")
    annotate(records)
    metrics = stages(records)
    boundary(records)
    nominal = [r for r in records if r["group"] == "nominal"]
    summary = []
    for task in TASKS:
        sub = [r for r in nominal if r["task"] == task]
        stats = dict(task=task, n=len(sub), success=sum(r["success"] for r in sub),
                     full=sum(r["coverage"] == "trajectory" for r in sub),
                     videos=sum(bool(r["video"]) for r in sub), stages=dict(Counter(r["stage"] for r in sub)))
        print(stats, flush=True)
        summary.append(stats)
    out.mkdir(parents=True, exist_ok=False)
    tables = {"stages": metrics, "controls": signal_summary(records), "preset_counts": presets_summary(presets),
              "sort": w, "caps": c, "insert": i, "align": align, "contacts": contacts, "objects": objects,
              "weight_windows": windows, "channels": channels, "insert_series": samples(i, it)}
    fields = (*ID, *COMMON, *DETAIL)
    tables["per_episode"] = [{k: r.get(k) for k in fields} for r in nominal]
    tables["diagnostic"] = [{k: r.get(k) for k in fields} for r in records if r["group"] != "nominal"]
    for name, table in tables.items():
        write(out/(name+".csv"), table)
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    if plot:
        from ovtm_audit_plots import render
        render(out, records, wt, ct, it)
    manifest = [dict(name=p.name, size=p.stat().st_size, sha256=sha(p)) for p in sorted(out.iterdir())]
    write(out/"manifest.csv", manifest)
    print({k: len(v) for k, v in tables.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verified", type=Path, required=True, help="ovtm_audit_inventory.py output directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    assemble(args.root, args.verified, args.out, args.plot)
