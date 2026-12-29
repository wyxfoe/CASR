"""Second reader of native task states, independent of the rollout and table writers.

No policy, simulator or raw FR3 demonstrations are loaded. The published
history paths are fixed. New and original keys pass through the same checks.
"""
import argparse
from collections import Counter
import json
import hashlib
from pathlib import Path
import numpy as np

from .plan import T, U, ALL, ALLOWED, CODE, SOURCE, history, require, sha, table, sim_key, train_key
from paper_nf.F.native import CONTRACT, CAPS, check_trace, rotations, tac_states

ADAPT = "adaptive_20261229_013742"
VT = "vt_baselines_20261228_173154"
OLD_ACT = "bench_dev_20261221/l20/devrecog07acta/recog/07/act_tactile"
NA = "N/A"


def read(p):
    return json.loads(p.read_text())


def source(runs, run, k):
    t, method, seed, scene = k
    if k in ALLOWED:
        path = run/"rollout"/t/f"{CODE[method]}_s{seed}"/str(scene)
    elif method in ("CASR", "Vision"):
        native_task = "univtac_grasp_classify" if t == U else T
        mode = "NF" if method == "CASR" else "V"
        path = runs/ADAPT/"rollout"/native_task/f"{mode}_s{seed}"/str(scene)
    elif t == U:
        path = runs/VT/"uni/sim"/f"{scene}_{CODE[method]}_tactile"
    elif seed == 0 and ALL[k] == "T1":
        return runs/OLD_ACT/f"scene_{scene}", runs/OLD_ACT/"results.json"
    else:
        path = runs/SOURCE/"M/external/rollout"/T/f"act_tactile_s{seed}"/str(scene)
    return path, path/("result.json" if t == U else "results.json")


def uni(folder, report, k, weight, trace):
    _, m, seed, scene = k
    tag = {"Vision": "V", "CASR": "NF", "ACT-VT": "act_tactile", "DP-VT": "diffusion_tactile"}[m]
    rough = scene in (8800, 8801, 8803)
    goal, other = ("orange", "green") if rough else ("green", "orange")
    require(report["checkpoint"] == weight and report["scene"] == scene and report["train_seed"] == seed
            and report["policy"] == tag and report["choice"] == ("rough" if rough else "plain")
            and report["goal"] == goal and report["clock_hz"] == 60 and report["physical_hz"] == 120
            and report["max_steps"] == 300 and report["prefix_start"] == int(m == "DP-VT")
            and report["force"] is False and report["contact_initialization"] == "official pre_move", f"U1 {k}")
    def pad_hit(name):
        item = trace["item"].astype(float)
        pad = trace[name][0].astype(float)
        basis = rotations(pad[3:])
        local = (item[:, :3] - pad[:3]) @ basis
        normal = rotations(item[:, 3:])[:, :, 2] @ basis[:, 2]
        return (np.abs(local-[0., 0., .015]) < [.02, .02, .01]).all(1) & (normal > .965)
    flags = pad_hit(goal)
    winner = bool(flags[-1])
    require(np.array_equal(trace["success"], flags) and report["success"] is winner, f"U1 pose {k}")
    meta = read(folder/"native/metadata.json")[str(scene)]
    require(meta["result"] == ("success" if winner else "failed"), f"U1 native verdict {k}")
    reset = read(folder/"reset.json")
    for key in ("q", "item", "green", "orange"):
        np.testing.assert_array_equal(trace[key][0], reset[key])
    data = np.r_[trace["q"][0], trace["item"][0], trace["orange"][0], trace["green"][0]]
    if winner:
        stage = "success"
    elif pad_hit(other).any():
        stage = "other_pad_pose_reached"
    else:
        stage = "no_valid_pad_pose"
    return report, data, dict(choice=report["choice"], correct_lift=NA, target_slot=NA,
                             permutation=NA, layout_delta_mm=NA, stage=stage)


def recog(folder, report, k, weight, trace, layout):
    _, m, seed, scene = k
    mode = {"Vision": "V", "CASR": "NF", "ACT-VT": "act_tactile", "DP-VT": "diffusion"}[m]
    expected = list(range(9000, 9005)) if m == "ACT-VT" and seed == 0 and ALL[k] == "T1" else [scene]
    require(report["seeds"] == expected and len(report["episodes"]) == len(expected)
            and report["episodes_completed"] == len(expected) and report["model"] == mode
            and report["checkpoint_sha256"] == weight and report["train_seed"] == seed
            and report["suite"] == "tac_recog" and report["task_id"] == 7 and report["backend"] == "gsmini"
            and report["score_type"] == "nominal" and report["score_complete"] is True
            and report["max_steps"] == 552 and report["replan_every_steps"] == 4
            and report["scene_reset"] == "fresh_per_seed" and report["control_hz"] == 20
            and report["success_timing"] == "first_satisfied_control_step"
            and hashlib.sha256(json.dumps(report["success_contract"], sort_keys=True).encode()).hexdigest()
            == CONTRACT, f"cap identity {k}")
    end = report["episodes"][expected.index(scene)]
    data = read(folder/"trace.json")
    goals = read(folder/"goals.json")
    require(end["seed"] == scene and end["status"] == "completed" and not end["perturbation"]["enabled"]
            and end["success"] == goals[-1]["success"] and len(goals) == end["steps"]
            and goals[-1] == end["goal_status"] and not any(g["success"] for g in goals[:-1])
            and data["dt"] == .05 and data["decimation"] == 5 and data["physics_dt"] == .01
            and data["object_names"] == CAPS, f"cap terminal {k}")
    fixed = np.array([layout["poses"][c]["position"][:2] for c in [*CAPS, "bowl"]])
    pre = np.vstack([np.asarray(data["reset"]["objects"])[:, :2], data["reset"]["destination"][:2]])
    error = float(abs(fixed-pre).max()*1000)
    require(error <= .1 and layout["scene"] == scene and layout["group"] == ALL[k], f"layout {k}")
    lift = int(tac_states(trace, goals) is not None)
    initial = np.r_[trace["joints"][0], trace["objects"][0, :, :7].ravel(), trace["destination"][0, :7]]
    stage = "success" if end["success"] else "lift_not_completed" if lift else "no_correct_lift"
    return end, initial, dict(choice=NA, correct_lift=lift, target_slot=layout["target_slot"],
                             permutation=layout["permutation"], layout_delta_mm=error, stage=stage)


def pair(rows, states):
    for k in sorted(rows):
        t, m, seed, scene = k
        base = (t, "CASR", seed, scene)
        x, y = states[k], states[base]
        d = (x-y).astype(float)
        yield dict(task=t, queue=ALL[k], train_seed=seed, scene_id=scene, method=m, reference="CASR",
                   book=rows[k]["book"], reference_book=rows[base]["book"],
                   same_recorded_pose=int(np.array_equal(x, y)),
                   max_arm_abs_mrad=abs(d[:7]).max()*1000, max_finger_abs_mm=abs(d[7:9]).max()*1000,
                   item_or_target_cap_l2_mm=np.linalg.norm(d[9:12] if t == U else d[16:19])*1000,
                   max_destination_abs_mm=abs(d[16:30].reshape(2, 7)[:, :3] if t == U else d[-7:-4]).max()*1000)


def rebuild(results, runs, run, out, prior_only=False):
    _, episodes, ledger = history(results/SOURCE/"tables")
    layouts = {d["scene"]: d for d in read(results/ADAPT/"data/scenes.json")["scenes"]}
    rows, states = {}, {}
    for k in sorted(ALL):
        t, m, seed, scene = k
        folder, native = source(runs, run, k)
        if k in ALLOWED:
            if prior_only:
                continue
            proof = read(run/"control/verified"/(train_key(k)+".json"))
            e = read(folder/"completed.json")
            require(e["checkpoint_sha256"] == proof["checkpoint_sha256"] and e["official_valid"] and
                    e["manifest_sha256"] == proof["manifest_sha256"], f"new identity {k}")
            receipt = sha(folder/"completed.json")
            trajectory = e["sha256"]["trajectory.npz"]
            require(sha(native) == e["sha256"][native.name] and
                    sha(run/"control/permits"/(sim_key(k)+".json")) == e["job_sha256"], f"native digest {k}")
        else:
            e = episodes[k]
            receipt = e["receipt_sha256"]
            trajectory = e["trajectory_sha256"]
        record = read(native)
        weight = e["checkpoint_sha256"]
        z = folder/"trajectory.npz"
        require(sha(z) == trajectory, f"trajectory hash {k}")
        with np.load(z, allow_pickle=False) as trace:
            end, initial, extra = (uni(folder, record, k, weight, trace) if t == U else
                                   recog(folder, record, k, weight, trace, layouts[scene]))
            check_trace(trace, end["steps"], end["success"], t, start=int(m == "DP-VT"))
        # The legacy five-scene ACT receipt was indexed as time_out in the NF table.
        legacy = t == T and m == "ACT-VT" and seed == 0 and ALL[k] == "T1"
        reason = "time_out" if legacy and end["reason"] == "policy time limit" else end["reason"]
        require(int(e["success"]) == int(end["success"]) and int(e["steps"]) == end["steps"]
                and e["reason"] == reason, f"receipt disagreement {k}")
        if t == T and k not in ALLOWED:
            require(int(e["correct_lift"]) == extra["correct_lift"], f"lift disagreement {k}")
        states[k] = initial.astype(float)
        rows[k] = dict(task=t, queue=ALL[k], method=m, train_seed=seed, scene_id=scene, book=ledger[k]["book"],
                       checkpoint_sha256=weight, receipt_sha256=receipt, native_sha256=sha(native),
                       reset_sha256=sha(folder/"reset.json"), trajectory_sha256=trajectory,
                       success=int(end["success"]), steps=end["steps"], reason=end["reason"], **extra)
    out.mkdir(exist_ok=False, parents=True)
    table(out/"native_check.csv", rows.values())
    table(out/"initial_differences.csv", pair(rows, states))
    print("NATIVE", len(rows), sum(x["success"] for x in rows.values()),
          Counter((x["queue"], x["stage"]) for x in rows.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "runs", "run", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--prior-only", action="store_true")
    rebuild(**vars(p.parse_args()))
