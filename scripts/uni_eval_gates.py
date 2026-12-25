"""Separate concurrent local pose tests from distance and describe the observed task motion."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from campaign_shared import FINGER
from fm_boundary_audit import save_json, table
from report_univtac import rotation
from tacmind_rollout import checksum, require
from uni_eval_compare import load_cohorts, tick
from uni_eval_metrics import training_reference


def spans(mask):
    """Inclusive state (or command) ranges. A single state has no duration implied."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return " ".join(str(a) if a == b-1 else f"{a}-{b-1}" for a, b in edges.reshape(-1, 2))


def best_within(values, mask):
    if not np.any(mask):
        return None, None
    t = int(np.argmin(np.where(mask, values, np.inf)))
    return t, values[t]


def gate_masks(g):
    xy = np.maximum(abs(g["goal_x_mm"]), abs(g["goal_y_mm"]))
    height = abs(g["goal_z_mm"])
    masks = dict(xy=xy < 20, z=height < 10, cos=g["goal_cos"] > .965,
                 other_xy=g["other_xy_ok"], other_pose=g["other_ok"])
    masks["pose"] = masks["xy"] & masks["z"] & masks["cos"]
    np.testing.assert_array_equal(masks["xy"], g["goal_xy_ok"])
    np.testing.assert_array_equal(masks["pose"], g["goal_ok"])
    return masks, xy, height


def relative_rotation(ee, item):
    """Item orientation relative to the hand, expressed as rotation from the initial offset."""
    rel = rotation(ee[:, 3:]).transpose(0, 2, 1) @ rotation(item[:, 3:])
    cosine = (np.trace(rel[0].T @ rel, axis1=1, axis2=2)-1)/2
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def gate_record(trial, ref):
    r, z, g, m = trial.r, trial.z, trial.g, trial.m
    masks, xy, height = gate_masks(g)
    a = z[r["goal"]][0, :2].astype(float) - z["green" if r["goal"] == "orange" else "orange"][0, :2]
    a /= np.linalg.norm(a)
    ee = z["ee"][:, :2].astype(float)
    hand = (ee-ee[0]) @ a * 1000
    tilt = relative_rotation(z["ee"], z["item"])
    tz, min_z = best_within(height, masks["xy"] & masks["cos"])
    tx, min_xy = best_within(xy, masks["z"] & masks["cos"])
    tmin = int(g["goal_mm"].argmin())
    require(tmin == r["nearest_goal_state"] and len(hand) == r["steps"]+1 and
            np.array_equal(masks["pose"], z["success"]), "wrong state alignment")
    keys = {k: r[k] for k in ("group", "policy", "schema", "scene", "goal", "success", "steps", "stage")}
    row = dict(**keys, **{k+"_states": spans(v) for k, v in masks.items()},
               min_z_in_xy_cos_mm=min_z, min_z_in_xy_cos_state=tz,
               min_xy_max_in_z_cos_mm=min_xy, min_xy_max_in_z_cos_state=tx,
               min_cos=g["goal_cos"].min(), nearest_state=tmin, nearest_mm=g["goal_mm"][tmin],
               final_mm=g["goal_mm"][-1], max_relative_angle_deg=tilt.max(),
               max_relative_ee_drift_mm=g["relative_ee_drift_mm"].max(),
               min_left_mm=trial.press[:, 0].min() if trial.press is not None else None,
               min_right_mm=trial.press[:, 1].min() if trial.press is not None else None,
               first_alarm_t=r["first_alarm_t"], alarm_commands=spans(m["alarm"]),
               first_recovery_t=r["recovery_after_alarm_t"], next_alarm_t=r["next_alarm_t"])
    for when, t in (("nearest", tmin), ("final", -1)):
        for name in ("x_mm", "y_mm", "z_mm", "cos"):
            row[when+"_"+name] = g["goal_"+name][t]
    # Reference limits are descriptive. No new treatment is applied to any of these channels.
    cols = [j for j in range(32) if j not in FINGER]
    packets = trial.requests
    peak = np.array([max(abs(req[f"x_native_{j}"]) for j in cols) for req in packets])
    row.update(other29_peak_z=peak.max(), other29_at_8_z=peak[1],
               first_other29_above_train_t=next((req["t"] for req, v in zip(packets, peak) if v > ref["peak_all"]), None))
    events = defaultdict(list, trial.events())
    if r["scene"] == 8801 and r["schema"] == "S1":
        for t in (0, 30, 32, 33, 35, 40):
            if t <= r["steps"] and t not in events:
                events[t].append("early")
        for name, mask in masks.items():
            starts = mask & ~np.r_[False, mask[:-1]]
            ends = ~mask & np.r_[False, mask[:-1]]
            for step in np.flatnonzero(starts):
                events[int(step)].append("enter "+name)
            for step in np.flatnonzero(ends):
                events[int(step)].append("leave "+name)
        if r["policy"] == "query":
            for t in range(237, 244):
                if t <= r["steps"] and t not in events:
                    events[t].append("late approach")
    selected = []
    for t in sorted(events):
        v = tick(trial, t, events[t], ref)
        v.update(max_xy_mm=xy[t], z_ok=masks["z"][t], cos_ok=masks["cos"][t],
                 hand_axis_mm=hand[t], relative_angle_deg=tilt[t])
        selected.append(v)
    return row, selected


def run(original, root, out):
    data = load_cohorts(original, root)[0]
    ref = training_reference(original)
    poses, selected = [], []
    for trial in data.values():
        row, events = gate_record(trial, ref)
        poses.append(row)
        if row["scene"] == 8801:
            selected.extend(events)
    require(len(poses) == 45, "wrong study size")
    out.mkdir(parents=True, exist_ok=False)
    table(out / "gates.csv", poses)
    table(out / "events_8801.csv", selected)
    save_json(out / "manifest.json", dict(script=checksum(__file__), episodes=len(poses), events=len(selected),
              files={p.name: checksum(p) for p in sorted(out.glob("*.csv"))}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    run(**vars(p.parse_args()))
