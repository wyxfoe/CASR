"""Join only sealed S0 and S1 cohorts. Same-number resets remain distinct physical observations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from campaign_shared import FINGER, HISTORY, read_job
from fm_boundary_audit import physical_condition, save_json, table
from fm_vision_probe import read
from tacmind_rollout import checksum, require
from uni_eval_metrics import geometry, LAGS, motion, training_reference
from univtac_data import EXEC, MODES, SEEDS
from verify_fm_campaign import read_npz, scene_delta

PAIRS = (("query", "vision"), ("query", "parallel"), ("hybrid", "parallel"))
METRICS = ("second_rewrite_mrad", "second_cmd_jump_mrad", "second_block_mae_mrad", "all_mae_mrad",
           "worst_joint_mae_mrad", "peak_post_step_mae_mrad", "peak_jump_mrad", "max_rewrite_mrad",
           "first_finger_mae_um", "second_finger_mae_um", "latency_p50_ms", "latency_p95_ms")
EVENTS = (("first_alarm_t", "alarm"), ("recovery_after_alarm_t", "recovered"),
          ("next_alarm_t", "again"), ("max_rewrite_t", "peak"), ("first_other_pose_state", "other pad"),
          ("nearest_goal_state", "closest"), ("steps", "terminal"))


def decode(x):
    if x in ("True", "False"):
        return x == "True"
    if not x:
        return None
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return x


def records(path):
    with path.open() as f:
        return [{k: decode(v) for k, v in r.items()} for r in csv.DictReader(f)]


def checked(folder, manifest, name):
    path = folder / (name + ".csv")
    require(checksum(path) == manifest["files"][path.name], "table changed " + str(path))
    return records(path)


def group_for(mode, schema):
    if schema == "S0":
        return "control02"
    require(schema == "S1" and mode in MODES, "wrong report configuration")
    return "fm_single01" if mode == "vision" else "a_"+mode


def episode_key(group, policy, scene):
    return f"{group}_{policy}_{scene}"


@dataclass
class Record:
    r: dict
    z: dict
    folder: Path
    g: dict
    m: dict
    press: np.ndarray | None
    requests: list

    def events(self):
        events = defaultdict(list)
        for t in (8, 16, 24, 48):
            if t <= self.r["steps"]:
                events[t].append("anchor")
        for k, name in EVENTS:
            t = self.r[k]
            if t is not None:
                require(0 <= t <= self.r["steps"], "event after termination")
                events[t].append(name)
        return dict(sorted(events.items()))


def load_cohorts(original, root, modes=MODES):
    ref = training_reference(original)
    result, calibration, signed, manifest_rows = {}, [], [], []
    for m in ("history", *[k for k in modes if k in HISTORY]):
        d = root / ("history" if m == "history" else m+"/verified")
        manifest = read(d/"manifest.json")
        rows = checked(d, manifest, "episodes")
        req = checked(d, manifest, "requests")
        axes = checked(d, manifest, "signed")
        if m == "history":
            require(len(rows) == 30 and Path(manifest["original"]).resolve() == original.resolve(),
                    "historical cohort changed")
            for group, sha in manifest["sources"].items():
                require(checksum(original / "output" / group / "complete.json") == sha, "wrong legacy source")
            for v in checked(d, manifest, "validation_cpu"):
                calibration.append(dict(environment="CPU cached tokens", **v))
        else:
            job = read_job(root/m/"job.json")
            transfer = read(root/m/"eval_transfer.json")
            require(job == manifest["job"] and job["job_id"] == "a_"+m and job["run_id"] == root.parent.name
                    and job["schema"] == "S1" and job["mode"] == m and manifest["episodes"] == len(rows) == 5
                    and len(req) == manifest["requests"] and manifest["exits"] == dict(worker=0, simulator=0)
                    and manifest["archive"] == transfer["job"]["archive"]
                    and transfer["job"]["spec_sha256"] == checksum(root/m/"job.json")
                    and transfer["job"]["revision"] == job["source_sha"] and transfer["job"]["job"] == job["job_id"]
                    and {a["side"] for a in transfer["receipts"]} == {"model", "sim"}
                    and len(transfer["receipts"]) == 2 and all(a["exit_code"] == 0 and a["rev"] == job["source_sha"]
                    and a["uuid"] == transfer["job"]["sides"][a["side"]] for a in transfer["receipts"]), "unsealed job")
            for k, sha in manifest["files"].items():
                require(checksum(d/k) == sha, "verifier artifact changed " + k)
            for v in checked(d, manifest, "validation"):
                calibration.append(dict(environment="H200 live encoders", policy=m, **v))
            manifest_rows.append(dict(job_id=job["job_id"], scene_count=len(rows), run_revision=job["source_sha"],
                       archive=manifest["archive"], checkpoint=job["checkpoint_sha256"], params=manifest["params"],
                       simulator=checksum(root/m/"sim/complete.json"), inputs=checksum(root/m/"inputs/inputs.json"),
                       transfer=checksum(root/m/"eval_transfer.json"), verified=checksum(d/"manifest.json"),
                       verify_revision=manifest["verification_revision"], calls=manifest["network_calls"],
                       requests=manifest["requests"], steps=manifest["steps"], successes=manifest["successes"]))
        for row in rows:
            group, mode, scene, schema = [row[k] for k in ("group", "policy", "scene", "schema")]
            require(scene in SEEDS and mode in MODES and (m == "history" or (mode == m and group == "a_"+m))
                    and (group_for(mode, schema) == group or (group, mode, schema) == ("fm_native01", "vision", "S0")),
                    "unexpected row")
            row.setdefault("source_batch", group)
            k = episode_key(group, mode, scene)
            require(k not in result, "duplicate episode " + k)
            sim = original/"output"/group if m == "history" else root/m/"sim"
            folder = sim/f"{scene}_{mode}"
            info = read(folder/"result.json")
            require(checksum(folder/"trajectory.npz") == row["hash"] and checksum(folder/"result.json") == row["result_sha256"]
                    and info["checkpoint"] == row["checkpoint_sha256"] == ref["weights"][mode]
                    and info["steps"] == row["steps"] and info["success"] == bool(row["success"]), "wrong episode")
            z = read_npz(folder/"trajectory.npz")
            press = None
            if row["controller_observed"]:
                p = folder / "controller.npz"
                require(checksum(p) == read(folder/"controller.json")["file"], "changed controller")
                press = read_npz(p)["press_mm"]
            def same(x):
                return x["scene"] == scene and (m != "history" or (x["group"], x["policy"]) == (group, mode))
            packets = [x for x in req if same(x)]
            require([r["t"] for r in packets] == list(range(0, row["steps"], EXEC))
                    and len(packets) == row["requests"] and not packets[0]["edits"], "request coverage")
            motion_data = motion(z)
            for r in axes:
                if same(r) and r["t"] == EXEC:
                    signed.append(dict(group=group, policy=mode, schema=schema, scene=scene, **{a: r[a] for a in
                        ("axis", "unit", "old", "new", "prev", "sent", "pre", "post", "controller",
                         "prev_minus_pre", "old_minus_prev", "new_minus_old", "sent_minus_new", "sent_minus_pre",
                         "sent_minus_prev", "post_minus_sent", "post_minus_pre")}))
            result[k] = Record(row, z, folder, geometry(z, row["goal"]), motion_data, press, packets)
    require(len(signed) == 8*len(result), "incomplete ninth command")
    return result, calibration, signed, manifest_rows


def cohort(data, mode, schema, scene):
    return data[episode_key(group_for(mode, schema), mode, scene)]


def summary(rows):
    require(sorted(x["scene"] for x in rows) == list(SEEDS), "not five scenes")
    first = rows[0]
    row = {k: first[k] for k in ("group", "policy", "schema")}
    row.update({k: sum(x[k] for x in rows) for k in ("success", "strict_second", "strict_all", "recurrence",
                   "any_alarm", "requests", "n_edited_requests", "n_edited_lag1", "n_edited_lag4", "n_edited_lag8", "steps")})
    row.update(both=sum(x["success"] and x["strict_all"] for x in rows),
               wrong_pose=sum(x["first_other_pose_state"] is not None for x in rows),
               late_success=sum(x["success"] and x["first_other_pose_state"] is not None for x in rows),
               failures=" ".join(str(x["scene"]) for x in rows if not x["success"]),
               recurrent_scenes=" ".join(str(x["scene"]) for x in rows if x["recurrence"]))
    for k in METRICS:
        worst = max(rows, key=lambda x: x[k])
        row[k+"_median"] = np.median([r[k] for r in rows])
        row[k+"_worst"] = worst[k]
        row[k+"_worst_scene"] = worst["scene"]
    for name in ("requests", "lag1", "lag4", "lag8"):
        row["edit_pct_"+name] = 100*row["n_edited_"+name]/row["requests"]
    return row


def pair_record(a, b, label):
    """b minus a for the same scene number. Use the common duration as a second view of tracking."""
    x, y = a.r, b.r
    require(x["scene"] == y["scene"], "unpaired scene")
    n = min(x["steps"], y["steps"])
    arm = (b.z["q"][0, :7].astype(float)-a.z["q"][0, :7])*1000
    return dict(pair=label, scene=y["scene"], reference=x["group"]+"_"+x["policy"], current=y["group"]+"_"+y["policy"],
                same_goal=int(x["goal"] == y["goal"]), same_choice=int(x["choice"] == y["choice"]),
                success_a=x["success"], success_b=y["success"], strict_a=x["strict_all"], strict_b=y["strict_all"],
                common_steps=n, common_mae_a_mrad=a.m["post_mae_mrad"][:n].mean(),
                common_mae_b_mrad=b.m["post_mae_mrad"][:n].mean(), arm_l2_mrad=np.linalg.norm(arm),
                **scene_delta(a.z, b.z), **{"delta_"+k: y[k]-x[k] for k in
                   ("success", "strict_second", "strict_all", "recurrence", *METRICS)})


def tick(record, t, events, ref):
    r, g, m = record.r, record.g, record.m
    z = record.z
    key = {k: r[k] for k in ("group", "policy", "schema", "scene")}
    v = dict(**key, state=t, seconds=t/60, events=" / ".join(events), **{k: x[t] for k, x in g.items()})
    if record.press is not None:
        v.update(press_l_mm=record.press[t, 0], press_r_mm=record.press[t, 1])
    if t < r["steps"]:
        v.update({k: x[t] for k, x in m.items() if np.isfinite(x[t])})
        if t % EXEC == 0:
            packet = record.requests[t//EXEC]
            projection = physical_condition(z["q"][max(0, t-8):t+1], False)[-1]
            raw = (projection-np.asarray(ref["cm"], "f"))/np.asarray(ref["cs"], "f")
            arm = [j for j in range(8, 32) if j not in FINGER]
            worst = arm[np.argmax(abs(raw[arm]))]
            v.update(arm_lag_peak_z=raw[worst], arm_lag_index=worst,
                     nonfingerlag_peak_z=max(abs(raw[i]) for i in range(32) if i not in FINGER),
                     edits=packet["edits"], worker_ms=packet["worker_ms"])
            for j, lag in zip(FINGER, LAGS):
                np.testing.assert_allclose(raw[j], packet[f"x_native_{j}"], atol=1e-7, rtol=1e-6)
                v[f"raw_lag{lag}_z"] = raw[j]
                v[f"input_lag{lag}_z"] = packet.get(f"x_{j}")
                v[f"edit_lag{lag}"] = packet[f"edit_lag{lag}"]
    return v


def write_comparison(original, root, out):
    data, calibration, axes, jobs = load_cohorts(original, root)
    ref = training_reference(original)
    require(len(data) == 45 and len(jobs) == 3, "incomplete campaign")
    pairs, series, events = [], [], []
    for s in SEEDS:
        for mode in MODES:
            a, b = cohort(data, mode, "S0", s), cohort(data, mode, "S1", s)
            pairs.append(pair_record(a, b, "S1-S0_"+mode))
        pairs.append(pair_record(data[episode_key("fm_native01", "vision", s)], cohort(data, "vision", "S1", s),
                                 "S1-native01_vision"))
        for b, a in PAIRS:
            pairs.append(pair_record(cohort(data, a, "S1", s), cohort(data, b, "S1", s), b+"-"+a))
    groups = defaultdict(list)
    rows = []
    for trial in data.values():
        r = trial.r
        groups[r["group"], r["policy"]].append(r)
        times = trial.events()
        for t in range(r["steps"]+1):
            if t not in times and r["scene"] != 8801:
                continue
            v = tick(trial, t, times.get(t, []), ref)
            if r["scene"] == 8801:
                series.append(v)
            if t in times:
                events.append(v)
        rows.append({k: r.get(k) for k in (
            "group", "schema", "policy", "scene", "choice", "goal", "success", "steps", "stage", "strict_second",
            "strict_all", "recurrence", "any_alarm", "first_alarm_t", "first_rewrite_gt50_t", "first_jump_gt50_t",
            "first_mae_gt5_t", "recovery_after_alarm_t", "next_alarm_t", "max_rewrite_t", "max_rewrite_axis",
            "second_rewrite_worst_joint", "worst_joint_mae_axis", *METRICS, "n_edited_requests", "requests",
            "first_edit_t", "n_edited_lag1", "n_edited_lag4", "n_edited_lag8", "first_edit_lag1_t",
            "first_edit_lag4_t", "first_edit_lag8_t", "first_block_axis_mm", "first_two_blocks_axis_mm",
            "first_goal_xy_state", "first_other_xy_state", "first_other_pose_state", "nearest_goal_state",
            "nearest_goal_x_mm", "nearest_goal_y_mm", "nearest_goal_z_mm", "nearest_goal_cos",
            "max_relative_ee_drift_mm", "first_lost_bilateral_state", "n_bilateral", "source_batch",
            "adopted_max_arm_mrad", "adopted_max_finger_um", "result_sha256", "hash")})
    summaries = [summary(group) for group in groups.values()]
    routes = []
    for mode in HISTORY:
        req = [q for s in SEEDS for q in cohort(data, mode, "S1", s).requests]
        for key in ("query_l2", "direct_l2", "casr_l2"):
            values = np.array([r[key] for r in req])
            routes.append(dict(policy=mode, metric=key, requests=len(req), velocity_calls=sum(r["calls"] for r in req),
                               minimum=values.min(), median=np.median(values), maximum=values.max(), gate=req[0]["gate"]))
    out.mkdir(parents=True, exist_ok=False)
    for name, values in (("episodes", rows), ("summary", summaries), ("pairs", pairs), ("ninth", axes),
                         ("events", events), ("timeline_8801", series), ("validation", calibration),
                         ("jobs", jobs), ("routes", routes)):
        table(out / (name+".csv"), values)
    save_json(out / "manifest.json", dict(episodes=len(data), new=15, script=checksum(__file__),
              history=checksum(root / "history/manifest.json"), jobs=jobs,
              files={p.name: checksum(p) for p in sorted(out.glob("*.csv"))}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    write_comparison(**vars(p.parse_args()))
