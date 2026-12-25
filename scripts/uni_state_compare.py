"""Read-only, per-episode Vision comparison. No policy, simulation or rendering calls."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import campaign_shared as shared
from casr_movie import read, require, sha, write
from fm_boundary_audit import diffs, first, univtac
from report_univtac import local_pose, predicate, rotation
from summarize_fm_boundary import read_csv
from univtac_data import EXEC, TASK
from verify_fm_campaign import qualify, read_npz, scene_delta

ORIGINAL = "5382814f248568ff069d16586eb78ca80edec5e0bbb2c8c999d1a89474961d0d"
HISTORICAL = {"control02": "S0", "fm_native01": "S0", "fm_single01": "S1"}
LABELS = {"control02": "S0 prior", "fm_native01": "S0 native", "fm_single01": "S1",
          "b_s2": "S2", "b_s3": "S3"}


def table(path, rows):
    require(rows, f"empty table {path}")
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recovery(fault, jumps, mae):
    if fault is not None:
        for start in range(fault+1, len(mae)-EXEC+1):
            if (jumps[start:start+EXEC] <= 50).all() and (mae[start:start+EXEC] <= 5).all():
                return start
    return None


def motion(z):
    """t indexes the command. q[t] is pre-command and q[t+1] is post-command."""
    u, p, q = (z[k].astype(float) for k in ("target", "predicted", "q"))
    n = len(u)
    require(p.shape == ((n+7)//8, 16, 8) and q.shape == (n+1, 9), "malformed trajectory")
    np.testing.assert_array_equal(u, p[:, :EXEC].reshape(-1, 8)[:n])
    ticks = np.arange(n)
    edge = (ticks > 0) & (ticks % EXEC == 0)
    arm_error = abs(q[1:, :7] - u[:, :7])*1e3
    finger_error = abs(q[1:, 7:] - u[:, 7:])*1e6
    mae = arm_error.mean(1)
    jumps = np.r_[0., abs(np.diff(u[:, :7], axis=0)).max(1)*1e3]
    jumps_um = np.r_[0., abs(np.diff(u[:, 7]))*1e6]
    rewrites = np.zeros(n)
    changes = []
    signed = []
    for i, t in enumerate(np.flatnonzero(edge), 1):
        values = dict(old=p[i-1, 8], new=p[i, 0], prev=u[t-1], sent=u[t],
                      pre=q[t, :8], post=q[t+1, :8])
        parts = diffs(**values)
        for j in range(8):
            scale, unit = (1e3, "mrad") if j < 7 else (1e6, "um")
            signed.append(dict(t=t, axis=f"J{j+1}" if j < 7 else "F1", unit=unit,
                               **{k: v[j]*scale for k, v in {**values, **parts}.items()}))
        row = dict(t=t, block_steps=min(EXEC, n-t), post_mae_mrad=mae[t],
                   block_mae_mrad=mae[t:t+EXEC].mean())
        for key, label in (("new_minus_old", "rewrite"), ("sent_minus_prev", "jump"),
                           ("sent_minus_new", "conversion"), ("post_minus_sent", "tracking"),
                           ("sent_minus_pre", "target_pre"), ("old_minus_prev", "old_increment")):
            a = parts[key]
            row.update({label+"_mrad": abs(a[:7]).max()*1e3,
                        label+"_axis": int(abs(a[:7]).argmax())+1,
                        label+"_finger_um": a[7]*1e6})
        rewrites[t] = row["rewrite_mrad"]
        changes.append(row)
    require(n >= 2*EXEC, "cannot grade an incomplete second block")
    second = changes[0]
    peak = max(changes, key=lambda r: r["rewrite_mrad"])
    # Legacy fm_boundary_audit restarts after the first executed jump or tracking fault.
    # The campaign also considers an earlier rewrite-only alarm as a possible start.
    execution = (jumps > 50) | (mae > 5)
    alarm = (rewrites > 50) | execution
    execution_start, any_start = first(execution), first(alarm)
    stable = recovery(execution_start, jumps, mae)
    stable_any = recovery(any_start, jumps, mae)
    later = first(alarm & (ticks > EXEC))
    summary = dict(second_rewrite_mrad=second["rewrite_mrad"],
                   second_rewrite_worst_joint=second["rewrite_axis"],
                   second_cmd_jump_mrad=second["jump_mrad"], second_jump_axis=second["jump_axis"],
                   second_target_pre_mrad=second["target_pre_mrad"],
                   first_block_mae_mrad=mae[:EXEC].mean(), second_block_mae_mrad=mae[EXEC:2*EXEC].mean(),
                   all_mae_mrad=mae.mean(), worst_joint_mae_mrad=arm_error.mean(0).max(),
                   worst_joint_mae_axis=int(arm_error.mean(0).argmax())+1,
                   peak_post_step_mae_mrad=mae.max(), max_rewrite_mrad=peak["rewrite_mrad"],
                   max_rewrite_axis=peak["rewrite_axis"], max_rewrite_t=peak["t"],
                   boundary_jump_max_mrad=jumps[edge].max(), within_jump_max_mrad=jumps[~edge].max(),
                   max_conversion_mrad=max(r["conversion_mrad"] for r in changes),
                   first_rewrite_gt50_t=first(rewrites > 50), first_jump_gt50_t=first(jumps > 50),
                   first_mae_gt5_t=first(mae > 5), first_alarm_t=any_start,
                   first_execution_alarm_t=execution_start,
                   rewrite_only_first=int(any_start != execution_start),
                   recovery_from_any_alarm_t=stable_any, recovery_changed=int(stable != stable_any),
                   after_any_recovery_alarm_t=None if stable_any is None else
                   first(alarm & (ticks >= stable_any+EXEC)),
                   later_rewrite_gt50=int((rewrites[2*EXEC:] > 50).sum()),
                   later_first_alarm_t=later, recovery_start_t=stable,
                   after_recovery_alarm_t=None if stable is None else first(alarm & (ticks >= stable+EXEC)),
                   second_rewrite_finger_um=second["rewrite_finger_um"],
                   second_jump_finger_um=second["jump_finger_um"],
                   peak_rewrite_finger_um=max(abs(r["rewrite_finger_um"]) for r in changes),
                   max_jump_finger_um=jumps_um.max(), track_f1_mae_um=finger_error[:, 0].mean(),
                   track_f2_mae_um=finger_error[:, 1].mean())
    summary.update(qualify(summary))
    summary["relapse"] = int(summary["strict_second"] and later is not None)
    steps = [dict(t=t, tracking_mae_mrad=mae[t], jump_mrad=jumps[t] if t else None,
                  rewrite_mrad=rewrites[t] if edge[t] else None, alarm=int(alarm[t]),
                  f1_tracking_um=finger_error[t, 0], f2_tracking_um=finger_error[t, 1])
             for t in range(n)]
    return summary, changes, signed, steps


def geometry(z, goal, press):
    """Use the fixed pre_move pad poses. State i precedes command i."""
    other = "green" if goal == "orange" else "orange"
    item, ee = z["item"].astype(float), z["ee"].astype(float)
    delta, cosine = local_pose(item, z[goal][0])
    alternate, alt_cos = local_pose(item, z[other][0])
    near_xy = (abs(delta[:, :2]) < .02).all(1)
    wrong = predicate(alternate, alt_cos)
    distance = np.linalg.norm(delta, axis=1)*1e3
    near = int(distance.argmin())
    axis = z[goal][0, :2].astype(float) - z[other][0, :2]
    axis /= np.linalg.norm(axis)
    displacement = (item[:, :2] - item[0, :2]) @ axis * 1e3
    rel = np.einsum("bi,bij->bj", item[:, :3] - ee[:, :3], rotation(ee[:, 3:]))
    drift = np.linalg.norm(rel - rel[0], axis=1)*1e3
    summary = dict(prefix_goal_projection_mm=displacement[EXEC],
                   first_xy=first(near_xy), nearest_state=near, nearest_mm=distance[near],
                   nearest_dx_mm=delta[near, 0]*1e3, nearest_dy_mm=delta[near, 1]*1e3,
                   nearest_dz_mm=delta[near, 2]*1e3, nearest_cosine=cosine[near],
                   other_pose_first=first(wrong), max_item_ee_drift_mm=drift.max(),
                   end_goal_mm=distance[-1], bilateral_states=None, first_nonbilateral=None)
    if press is not None:
        require(press.shape == (len(item), 2) and np.isfinite(press).all(), "invalid indentation")
        bilateral = press.min(1) > 0
        summary.update(bilateral_states=int(bilateral.sum()), first_nonbilateral=first(~bilateral))
    positions = [dict(state=i, goal_mm=distance[i], dx_mm=d[0]*1e3, dy_mm=d[1]*1e3,
                      dz_mm=d[2]*1e3, cosine=cosine[i], projected_mm=displacement[i],
                      other_mm=np.linalg.norm(alternate[i])*1e3, other_pose=int(wrong[i]),
                      item_ee_drift_mm=drift[i], success=int(z["success"][i]),
                      left_mm=None if press is None else press[i, 0],
                      right_mm=None if press is None else press[i, 1])
                 for i, d in enumerate(delta)]
    return summary, positions


def controller(folder, z, required):
    if not required:
        return None, None
    c = read_npz(folder / "controller.npz")
    receipt = read(folder / "controller.json")
    require(receipt["file"] == sha(folder / "controller.npz") and
            receipt["result"] == sha(folder / "result.json"), "unsealed controller data")
    np.testing.assert_array_equal(c["physics"], z["physical"])
    broadcast = z["target"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]]
    for key in ("receiver", "sim_buffer", "adopted"):
        np.testing.assert_array_equal(c[key][1:], broadcast)
    return c["press_mm"], receipt["file"]


def timing(ms):
    require(ms.ndim == 1 and np.isfinite(ms).all() and (ms > 0).all(), "worker_ms")
    return dict(rtt_p50_ms=np.median(ms), rtt_p95_ms=np.percentile(ms, 95),
                rtt_peak_ms=ms.max(), rtt_first3_p50_ms=np.median(ms[:3]),
                rtt_after3_p50_ms=np.median(ms[3:]) if len(ms) > 3 else None)


def group_source(original, batch, group):
    if group in HISTORICAL:
        folder = original / "univtac_20261223" / "output" / group
        archive = original / "fm_boundary_20261225"
        summary = (archive / "observed" / "episodes.csv" if group == "control02"
                   else archive / (group+"_verified") / "decisions.csv")
        return folder, HISTORICAL[group], ORIGINAL, summary
    run = batch / group[2:]
    job = shared.read_job(run / "job.json")
    done = read(run / "train_verified.json")
    require(job["run_id"] == batch.parent.name and job["job_id"] == group and
            job["mode"] == "vision" and job["variant"] == "native" and
            job["schema"] == done["schema"] and done["exit_code"] == 0 and
            job["checkpoint_sha256"] == done["checkpoint_sha256"] == sha(run / "train/policy.pt"),
            "evaluation does not match this final-step checkpoint")
    verified = run / "verified"
    summary = next((verified / name for name in ("decisions.csv", "episodes.csv")
                    if (verified / name).is_file()), None)
    require(summary is not None, f"missing independent episode verification for {group}")
    seal = read(verified / "manifest.json")
    require(seal["job"] == job and seal["revision"] == job["source_sha"] and
            seal["archive"] == (run / "sim/source.sha256").read_text().strip() and
            seal["exits"] == {"worker": 0, "simulator": 0} and
            seal["files"][summary.name] == sha(summary), "invalid evaluation receipt")
    return run / "sim", job["schema"], job["checkpoint_sha256"], summary


def check_independent(path, episodes):
    refs = [r for r in read_csv(path) if r.get("task", TASK) == TASK
            and r.get("policy", "vision") == "vision"]
    require(len(refs) == 5 and {r["scene"] for r in refs} == set(shared.SCENES),
            "expected five verified Vision scenes")
    for row in episodes:
        ref, = [r for r in refs if r["scene"] == row["scene"]]
        keys = {key: key for key in ("success", "steps", "second_rewrite_mrad", "second_cmd_jump_mrad",
                "second_block_mae_mrad", "all_mae_mrad", "max_rewrite_mrad", "strict_second",
                "strict_all", "recovery_start_t") if key in ref}
        if row["group"] not in HISTORICAL:
            require((row["group"], row["schema"], row["checkpoint_sha256"], row["choice"], row["goal"]) ==
                    (ref["job_id"], ref["schema"], ref["checkpoint_sha256"], ref["choice"], ref["goal"])
                    and ref["variant"] == "native" and ref["train_seed"] == 0 and
                    ref["n_edited_requests"] == 0, "wrong verified configuration")
            keys.update(recovery_start_t="recovery_start_t", recovery_after_alarm_t="recovery_from_any_alarm_t",
                        first_alarm_t="first_alarm_t", next_alarm_t="after_any_recovery_alarm_t",
                        first_other_pose_state="other_pose_first", first_block_axis_mm="prefix_goal_projection_mm",
                        first_lost_bilateral_state="first_nonbilateral", max_relative_ee_drift_mm="max_item_ee_drift_mm",
                        latency_p50_ms="rtt_p50_ms", latency_p95_ms="rtt_p95_ms")
        for key, observed_key in keys.items():
            observed = row[observed_key]
            label = f'{row["group"]} {row["scene"]} {key}'
            if ref[key] is None or observed is None:
                require(observed is ref[key], "missing or unexpected value " + label)
            else:
                np.testing.assert_allclose(observed, ref[key], rtol=1e-6, atol=1e-6, err_msg=label)
        if "hash" in ref:
            require(row["trajectory_sha256"] == ref["hash"], "different trajectory")


def read_episode(source, group, schema, checkpoint, scene):
    folder = source / f"{scene}_vision"
    record = read(folder / "result.json")
    trace = univtac(folder, group, checkpoint)
    z = read_npz(trace.path)
    require(trace.mode == "vision" and trace.seed == scene and
            record["choice"] in ("rough", "plain") and
            record["goal"] == ("orange" if record["choice"] == "rough" else "green") and
            (trace.success and record["reason"] == "success" or
             not trace.success and (record["reason"] == "early_stop" or
             (record["reason"] == "step_limit" and len(trace.sent) == 300))) and
            len(z["worker_ms"]) == len(trace.plans), "inconsistent trial identity or termination")
    press, controller_sha = controller(folder, z, group != "control02")
    summary, changes, signed, steps = motion(z)
    pose, positions = geometry(z, record["goal"], press)
    info = dict(group=group, schema=schema, scene=scene, choice=record["choice"], goal=record["goal"],
                success=int(trace.success), reason=record["reason"], stage=trace.score["stage"],
                steps=len(trace.sent), requests=len(trace.plans), elapsed_s=record["elapsed_s"],
                **summary, **pose, **timing(z["worker_ms"]), checkpoint_sha256=checkpoint,
                trajectory_sha256=record["files"]["trajectory.npz"], controller_sha256=controller_sha)
    return info, changes, signed, steps, positions, z


def events(row, positions, steps):
    """No extrapolation beyond the last recorded state. Commands end one sample earlier."""
    labels = [(f"t={t}", t) for t in (8, 16, 24, 48)]
    labels.extend((key, row[key]) for key in ("first_alarm_t", "first_execution_alarm_t",
                  "max_rewrite_t", "recovery_start_t", "recovery_from_any_alarm_t",
                  "after_recovery_alarm_t", "nearest_state", "other_pose_first", "first_nonbilateral"))
    labels.append(("terminal", row["steps"]))
    by_tick = {}
    for label, t in labels:
        if t is not None and t < len(positions):
            by_tick.setdefault(t, []).append(label)
    result = []
    for t in sorted(by_tick):
        command = steps[t] if t < len(steps) else dict.fromkeys(steps[0])
        result.append(dict(events="|".join(by_tick[t]), **positions[t], **command))
    return result


def aggregate(group, episodes):
    require([r["scene"] for r in episodes] == list(shared.SCENES), "duplicate/missing trials")
    row = dict(group=group, schema=episodes[0]["schema"], n=len(episodes))
    for key in ("success", "strict_second", "strict_all", "relapse", "any_alarm", "steps", "requests",
                "rewrite_only_first", "recovery_changed"):
        row[key] = sum(r[key] for r in episodes)
    for key in ("second_rewrite_mrad", "second_cmd_jump_mrad", "second_block_mae_mrad",
                "all_mae_mrad", "worst_joint_mae_mrad", "peak_post_step_mae_mrad",
                "max_rewrite_mrad", "max_conversion_mrad", "track_f1_mae_um", "track_f2_mae_um",
                "rtt_p50_ms", "rtt_p95_ms", "rtt_peak_ms", "rtt_first3_p50_ms", "rtt_after3_p50_ms",
                "common_mae_mrad", "max_item_ee_drift_mm"):
        values = [r[key] for r in episodes if r[key] is not None]
        row[key+"_median"] = np.median(values) if values else None
        row[key+"_worst"] = max(values, default=None)
    return row


def compare(original, batch, out, history_only=False):
    groups = list(HISTORICAL if history_only else LABELS)
    tables = {k: [] for k in ("episodes", "boundaries", "signed", "steps", "positions",
              "events_8801", "reset", "pairs", "groups", "requests")}
    raw = {}
    sources = {}
    for group in groups:
        source, schema, checkpoint, summary = group_source(original, batch, group)
        require((source / "exit_code").read_text().strip() == "0", "simulation exit code")
        sources[group] = dict(archive=(source / "source.sha256").read_text().strip(),
                              summary_sha256=sha(summary), checkpoint=checkpoint)
        group_episodes = []
        for scene in shared.SCENES:
            row, changes, signed, steps, positions, z = read_episode(source, group, schema, checkpoint, scene)
            group_episodes.append(row)
            raw[group, scene] = z
            keys = dict(group=group, schema=schema, scene=scene)
            tables["reset"].append(dict(keys, choice=row["choice"], goal=row["goal"],
                **{f"{k}_{i}": v for k in ("q", "ee", "item", "orange", "green")
                   for i, v in enumerate(z[k][0])}))
            durations = [dict(t=EXEC*i, rtt_ms=value) for i, value in enumerate(z["worker_ms"])]
            for name, records in (("boundaries", changes), ("signed", signed), ("steps", steps),
                                  ("positions", positions), ("requests", durations)):
                tables[name].extend(dict(keys, **r) for r in records)
            if scene == 8801:
                tables["events_8801"].extend(dict(keys, **r) for r in events(row, positions, steps))
        check_independent(summary, group_episodes)
        tables["episodes"].extend(group_episodes)
    for scene in shared.SCENES:
        matched = [r for r in tables["episodes"] if r["scene"] == scene]
        require(len({(r["choice"], r["goal"]) for r in matched}) == 1, "different scene identity")
        common = min(r["steps"] for r in matched)
        for row in matched:
            z = raw[row["group"], scene]
            row.update(common_steps=common, common_mae_mrad=abs(z["q"][1:common+1, :7].astype(float)
                       - z["target"][:common, :7]).mean()*1e3)
        for a, b in combinations(groups, 2):
            tables["pairs"].append(dict(scene=scene, reference=a, comparison=b,
                                        **scene_delta(raw[a, scene], raw[b, scene])))
    for group in groups:
        rows = [r for r in tables["episodes"] if r["group"] == group]
        tables["groups"].append(aggregate(group, rows))
    tables["ninth"] = [r for r in tables["signed"] if r["t"] == EXEC]
    columns = ("group", "schema", "scene", "success", "strict_second", "strict_all",
               "first_rewrite_gt50_t", "first_jump_gt50_t", "first_mae_gt5_t", "first_alarm_t",
               "first_execution_alarm_t", "rewrite_only_first", "recovery_start_t",
               "recovery_from_any_alarm_t", "recovery_changed", "after_recovery_alarm_t",
               "after_any_recovery_alarm_t")
    tables["recovery"] = [{k: r[k] for k in columns} for r in tables["episodes"]]
    out.mkdir(parents=True, exist_ok=False)
    for k, records in tables.items():
        table(out / (k+".csv"), records)
    write(out / "manifest.json", dict(reference_only=history_only, sources=sources,
          groups=groups, episodes=len(tables["episodes"]), files={p.name: sha(p)
          for p in sorted(out.glob("*.csv"))}, script_sha256=sha(__file__)))
    for r in tables["groups"]:
        print(r["group"], *(r[k] for k in ("success", "strict_second", "strict_all", "relapse",
              "second_rewrite_mrad_median", "all_mae_mrad_median", "rtt_p50_ms_median")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("original", "batch", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--history-only", action="store_true")
    a = p.parse_args()
    compare(a.original, a.batch, a.out, a.history_only)
