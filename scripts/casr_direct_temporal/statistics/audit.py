"""Private CPU audit of native outcomes, measured poses and model input provenance.

Reads no image pixels, checkpoints or videos. Media byte checks and archive readback
are separate from this audit. The official TaskSuccessMonitor verdict is immutable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .resets import load_resets, public_reset_inputs
from .physical import CAPS, MODALITIES, array_hash, initial_poses, review_physics
from .records import (ADDED, EVENTS, HISTORICAL, MODES, digest, fresh, load_records, read,
                      require, save_json, sha256, write)


# Recorded nominal task-goal definition from the public NF audit, canonical JSON.
CONTRACT = "540468c665a1f4f8b61afe7a247a16d5d925e80c66e915a2aed2c843740e2cb1"


def file_json(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Digest mismatch for {path.name}")
    return json.loads(raw)


def compare(row, **values):
    for key, value in values.items():
        require(key in row and row[key] == value, f"Native record mismatch at {key}")


def csv_matches(row, **values):
    for key, value in values.items():
        if isinstance(value, float):
            valid = abs(float(row[key]) - value) < 1e-9
        else:
            valid = row[key] == ("" if value is None else str(value))
        require(valid, f"Episode table mismatch at {key}")


def load_npz(path, receipt, r):
    require(sha256(path) == receipt[path.name] == r[path.stem + "_sha256"], f"Changed {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), "Duplicate trajectory array")
        return dict(archive)


def check_terminal(report, identity, r):
    seed, scene = identity["seed"], identity["scene"]
    compare(report, task_id=7, suite="tac_recog", backend="gsmini", score_type="nominal",
            model=r["mode"], revision=r["revision"], checkpoint_sha256=r["checkpoint_sha256"],
            train_seed=seed, max_steps=552, seeds=[scene], scene_reset="fresh_per_seed",
            success_timing="first_satisfied_control_step", status="completed", score_complete=True,
            development_only=True, episodes_requested=1, episodes_completed=1,
            replan_every_steps=4, control_hz=20, replan_hz=5)
    raw = json.dumps(report["success_contract"], sort_keys=True).encode()
    require(hashlib.sha256(raw).hexdigest() == CONTRACT, "Official goal definition changed")
    end, = report["episodes"]
    compare(end, seed=scene, status="completed")
    compare(end["perturbation"], enabled=False, kinds=[], object_scale=1.0)
    success = end["success"]
    require(type(success) is bool, "Missing official Boolean")
    compare(report, successes=int(success), success_rate=float(success))
    csv_matches(r, success=int(success), reason=end["reason"], steps=end["steps"])
    return end


def check_plans(r, plans, requests, z, identity):
    current = r["visual_sampling"] == "current"
    short = r["visual_sampling"] == "short"
    tactile = r["parent_mode"] != "V"
    calls = int(r["requests"])
    require(len(requests) == calls and plans["gates"].shape == (calls, 20, 16, 3)
            and plans["noise"].shape == (calls, 16, 8) and np.isfinite(plans["noise"]).all(), "Plan axes")
    for i, active in enumerate((r["parent_mode"] == "D", r["parent_mode"] == "NF", True)):
        g = plans["gates"][..., i]
        require(np.all((g >= 0) & (g <= 1)) if active else np.all(g == -1), f"Gate routing {i}")
    for i, packet in enumerate(requests):
        t = 4 * i
        pad = [max(0, k) for k in range(t-31, t+1)]
        past = [max(0, t-j) for j in (range(16, 0, -1) if short else range(31, 0, -2))]
        rgb = [t]*17 if current else past + [t]
        compare(packet, **identity, t=t, current_indices=[t]*4, rgb_indices=rgb, touch_indices=pad,
                history_source_indices=[t]*4 if current else past, length=min(t, 31),
                executed=min(4, int(r["steps"])-t), uses_touch=tactile,
                noise_sha256=array_hash(plans["noise"][i]), gates_sha256=array_hash(plans["gates"][i]),
                prediction_sha256=array_hash(plans["target"][i]))
        require(abs(packet["time_s"] - t / 20) < 1e-9, "Impossible planning time")
        if r["mode"] != r["parent_mode"]:
            compare(packet, wire_rgb_indices=[t] if current else rgb,
                    wire_touch_indices=pad if tactile else [], noise_key=[0, "recog/07", identity["scene"], t, "sample"])
        if r["mode"] in ADDED:
            compare(packet, parent_mode="D", spatial_rule="intact", ablation_id=r["mode"],
                    visual_sampling=r["visual_sampling"])
        hashes = packet["input_sha256"]
        compare(hashes, length=array_hash(np.int64(min(t, 31))), state=array_hash(z["joints"][t]))
        require(all(digest(h) for h in hashes.values()) and "touch" in hashes and "rgb" in hashes, "Input hashes")
    csv_matches(r, first_noise_sha256=requests[0]["noise_sha256"],
                first_rgb_sha256=requests[0]["input_sha256"]["rgb"])


def check_summary(score, r, evidence, identity):
    compare(score, official_valid=True, receipt_sha256=r["receipt_sha256"], native_sha256=r["results_sha256"],
            source_sha256=r["scorer_sha256"])
    compare(score["checks"], frames=int(r["steps"])+1, decoded_per_stream=int(r["steps"])+1,
            verified_input_packets=int(r["requests"]))
    signed = score["episode"]
    compare(signed, **identity, success=bool(int(r["success"])), steps=int(r["steps"]),
            reason=r["reason"], **{k: v for k, v in evidence.items() if k != "arm_mae_mrad"})
    require(abs(signed["arm_mae_mrad"] - evidence["arm_mae_mrad"]) < 1e-9, "Tracking error differs")
    for k in ("selection", "selection_target", "selection_t", "selection_source", "no_clear_selection",
              "selection_request_t", "first_touch_tick", "first_read_request_t", "first_probe_target",
              "first_rejection_request_t", "first_next_motion_t", "tactile_path", "placement", "probes"):
        csv_matches(r, **{k: signed[k]})
    contacts = score["events"]
    require(len(contacts) == int(r["probes"]), "Probe count")
    for name in EVENTS:
        values = [e[name] for e in contacts]
        require(set(values) <= {None, -1, 0, 1}, "Probe label")
        counts = {name+"_num": values.count(1), name+"_den": values.count(1)+values.count(0),
                  name+"_unknown": values.count(-1), name+"_ineligible": values.count(None)}
        csv_matches(r, **counts)
        compare(signed, **counts)


def check_frames(rows, trace, identity):
    require(len(rows) == trace["steps"] + 1, "Boundary count")
    for i, row in enumerate(rows):
        compare(row, scene_seed=identity["scene"], t=i, sim_step=i+trace["first_counter"],
                request_t=4*(i//4) if i < trace["steps"] else None)
        require(abs(row["time_s"] - i / 20) < 1e-9 and set(row["sha256"]) == set(MODALITIES)
                and all(digest(v) for v in row["sha256"].values()), "Sensor clock or digest")


def validate(root, r):
    mode, seed, scene = r["mode"], int(r["seed"]), int(r["scene"])
    suffix = Path("recog07") / f"{mode}_s{seed}" / str(scene)
    base = root / "rollout" / suffix
    identity = dict(task="recog07", mode=mode, seed=seed, scene=scene, checkpoint_sha256=r["checkpoint_sha256"],
                    revision=r["revision"])
    done = file_json(base / "completed.json", r["receipt_sha256"])
    compare(done, **identity, group=r["queue"], train_seed=seed, scene_seed=scene,
            success=bool(int(r["success"])), reason=r["reason"], steps=int(r["steps"]),
            requests=int(r["requests"]), official_valid=True, consumed=True, gate_order=["gf", "gq", "gh"])
    compare(done["dispatched"], attempt=int(r["attempt"]), config_hash=r["rollout_config_sha256"])
    require(done["geometry"]["matches"], "Geometry mismatch")
    if mode in ADDED:
        compare(done, ablation_id=mode, parent_mode="D", spatial_rule="intact", visual_sampling=r["visual_sampling"])
    hashes = done["sha256"]

    def native(name):
        digest_value = hashes[name + ".json"]
        if name + "_sha256" in r:
            require(digest_value == r[name + "_sha256"], f"File reference {name}")
        return file_json(base / (name + ".json"), digest_value)

    report, trace, reset = map(native, ("results", "trace", "reset"))
    end = check_terminal(report, identity, r)
    compare(trace, **identity, object_names=CAPS, quaternion="wxyz", destination="bowl", steps=end["steps"],
            goal=end["goal_status"], layout=done["layout"], score=report["success_contract"],
            dt=.05, physics_dt=.01, decimation=5)
    compare(trace, **reset)
    csv_matches(r, target_slot=trace["layout"]["target_slot"])
    z, plans = (load_npz(base / (name+".npz"), hashes, r) for name in ("trajectory", "plans"))
    evidence = review_physics(z, plans, native("goals"), trace, end)
    role = "success" if end["success"] else next((stage for key, stage in
           (("target_lift_i", "no_correct_lift"), ("geometry_i", "no_geometry"), ("released_i", "no_release"))
           if evidence[key] is None), "not_stable")
    csv_matches(r, **evidence, stage=role)
    poses = initial_poses(trace, z)
    csv_matches(r, **{name+"_sha256": array_hash(a) for name, a in poses.items()})
    frames = native("frames")
    check_frames(frames, trace, identity)
    check_plans(r, plans, native("requests"), z, identity)
    score = file_json(root / "media" / suffix / "score.json", r["score_sha256"])
    check_summary(score, r, evidence, identity)
    if digest(r.get("video_sha256")):
        compare(score["video"], sha256=r["video_sha256"], decoded_frames=end["steps"]+1, fps=20, pts_checked=True)
    results = dict(mode=mode, seed=seed, scene=scene, receipt_sha256=r["receipt_sha256"],
                   results_sha256=hashes["results.json"], trajectory_sha256=hashes["trajectory.npz"],
                   requests=len(plans["t"]), steps=end["steps"], success=int(end["success"]),
                   reason=end["reason"], **evidence)
    first = frames[0]
    pose_record = dict(mode=mode, seed=seed, scene=scene, receipt_sha256=r["receipt_sha256"],
                       first_counter=trace["first_counter"],
                       layout_sha256=hashlib.sha256(json.dumps(trace["layout"]["poses"], sort_keys=True).encode()).hexdigest(),
                       **{k+"_sha256": first["sha256"][k] for k in MODALITIES},
                       **{k: json.dumps(a.tolist(), separators=(",", ":")) for k, a in poses.items()})
    return results, pose_record


def historical_hardware(path, rows):
    """Use dispatch-linked device labels in the frozen reset audit, never policy guesses."""
    devices = {}
    source = sha256(path)
    for row in read(path):
        for prefix in ("left", "right"):
            key = row[prefix], int(row["seed"]), int(row["scene"])
            receipt = row[prefix+"_receipt"]
            require(receipt == rows[key]["receipt_sha256"], f"Renderer receipt {key}")
            label = row[prefix+"_device"]
            require(devices.setdefault(key, label) == label, "Inconsistent renderer")
    for (mode, seed, scene), r in rows.items():
        if mode in HISTORICAL:
            yield dict(mode=mode, seed=seed, scene=scene, renderer=devices[mode, seed, scene],
                       receipt_sha256=r["receipt_sha256"], evidence_sha256=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--legacy-reset", type=Path, help="ST reset/reset_pairs.csv to recover historical GPU labels")
    for name in ("adaptive", "current", "st", "supplement"):
        parser.add_argument("--"+name, type=Path, required=name != "supplement")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    modes = MODES if args.supplement else HISTORICAL
    table = load_records(args.episodes, modes, args.models)
    output = fresh(args.out)
    terminal, poses = [], []
    for key, row in table.items():
        m = row["mode"]
        root = (args.supplement if m in ADDED else args.adaptive if m == row["parent_mode"]
                else args.current if m.endswith("_CUR") else args.st)
        try:
            a, p = validate(root, row)
        except Exception as exc:
            raise ValueError(f"Raw evidence check failed at {key}: {exc}") from exc
        terminal.append(a)
        poses.append(p)
    write(output / "native_recheck.csv", terminal)
    write(output / "reset_evidence.csv", poses)
    verified_poses = load_resets(output / "reset_evidence.csv", modes, table)
    write(output / "reset_inputs.csv", public_reset_inputs(verified_poses, modes))
    if args.legacy_reset:
        write(output / "historic_renderers.csv", historical_hardware(args.legacy_reset, table))
    summary = {}
    for m in modes:
        trials = [r for r in terminal if r["mode"] == m]
        summary[m] = {k: sum(r[k] for r in trials) for k in ("correct_lift", "success", "steps", "requests")}
        summary[m]["episodes"] = len(trials)
    save_json(output / "native_audit.json", dict(episodes=len(table), success_contract_sha256=CONTRACT,
              per_episode_sha256=sha256(args.episodes), results=summary, numeric_mismatches=0,
              scope="Native verdict, physical checks, reset hashes, all plan indices, gates and contact counts. "
                    "No inference, video or pixel decoding."))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
