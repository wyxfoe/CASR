"""CPU reconstruction of the five original, officially scored ACT-Tactile T1 episodes."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import zipfile

import cv2
import numpy as np

from adaptive_tac_scenes import NATIVE_TASK, OBJECTS, T1
from adaptive_tac_score import stages
from paper_nf.A.contract import MODE, SCRIPTS, model_record
from recog07_freeze_report_trace import arrays, trace_checks
from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, check_commands
from recog07_freeze_rollout_io import MAX_STEPS, SHAPES, encoded, hashes, publish
from report_tacmind_trials import task_report
from tacmind_rollout import PADS, PREFIX, checksum, read, require
from timeline_recog_collect import policy_pad
from timeline_recog_events import SIDES, tactile_series

BENCH = "bench_dev_20261221"
RUNS = {MODE: "devrecog07acta", "act": "rrecog07acta", "diffusion": "rrecog07diffusiona"}
DEV = "casr_development"
RESULTS = SCRIPTS.parent / "docs/results"


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(path, data):
    require(data, "empty table " + path.name)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def finish(out):
    with (out / "SHA256SUMS").open("x") as f:
        for name, digest in hashes(out).items():
            if name != "SHA256SUMS":
                f.write(f"{digest}  {name}\n")
    publish(out / "READY", {"SHA256SUMS": checksum(out / "SHA256SUMS")})


def nominal(runs, results, mode):
    bench = runs / BENCH
    name = RUNS[mode]
    base = bench / "l20" / name / NATIVE_TASK / mode
    source, = [r for r in rows(results / DEV / "nominal_sources.csv")
               if r["task"] == NATIVE_TASK and r["policy"] == mode]
    check = task_report(bench, name, NATIVE_TASK, modes=(mode,), reference="act01" if mode == MODE else "rgb01")
    report = read(base / "results.json")
    require(source["receipt"] == "runs/" + (base / "results.json").relative_to(runs).as_posix()
            and source["sha256"] == check["trials"][mode]["results_sha256"]
            and source["checkpoint"] == report["checkpoint_sha256"] and report["seeds"] == list(T1)
            and report["scene_reset"] == "fresh_per_seed" and report["max_steps"] == MAX_STEPS
            and report["suite"] == "tac_recog" and report["task_id"] == 7 and report["backend"] == "gsmini"
            and report["success_timing"] == "first_satisfied_control_step", "wrong T1 source")
    return base, report, source


def trace_files(path, report, row, *, include_pixels=False):
    tr = read(path / "trace.json")
    require({"reset.json", "goals.json", "trajectory.npz"} <= set(tr["files"])
            and ("rgb.zip" in tr["files"]) == (path / "rgb.zip").is_file(), "incomplete historical trace")
    files = ["reset.json", "goals.json", "trajectory.npz"]
    if include_pixels:
        files.append("rgb.zip")
    for name in files:
        require(checksum(path / name) == tr["files"][name], "changed historical " + name)
    reset, goals = read(path / "reset.json"), read(path / "goals.json")
    require(all(tr[k] == v for k, v in reset.items()) and tr["task"] == NATIVE_TASK
            and tr["mode"] == report["model"] and tr["scene_seed"] == row["seed"] and tr["train_seed"] == 0
            and tr["steps"] == row["steps"] == len(goals) and tr["goal"] == goals[-1] == row["goal_status"]
            and tr["score"] == report["success_contract"] and tr["pre_reset"] == bool(row["terminated"] or row["truncated"])
            and (tr["dt"], tr["physics_dt"], tr["decimation"]) == (.05, .01, 5)
            and tuple(tr["object_names"]) == OBJECTS[:3] and tuple(tr["joint_names"]) == JOINTS
            and tuple(tr["scene_keys"]) == SCENE_KEYS and tuple(Path(x).name for x in tr["filters"]) == OBJECTS[:3]
            and tr["destination"] == "bowl" and tr["quaternion"] == "wxyz", "wrong T1 trace")
    return tr, goals


def pads(path, n):
    """Decode only indexed lossless GSmini PNGs. The archived camera JPEGs are lossy."""
    touch = np.empty((n, 2, 28, 16), np.uint8)
    with zipfile.ZipFile(path) as archive:
        for j, side in enumerate(PADS):
            names = sorted(name for name in archive.namelist() if name.startswith(side+"/"))
            require(names == [f"{side}/{i:05d}.png" for i in range(n)], "missing or duplicate pad frame")
            for t, name in enumerate(names):
                bgr = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
                require(bgr is not None and bgr.shape == SHAPES[side], "invalid historical pad")
                touch[t, j] = policy_pad(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return touch


def current_frame(events, z, touch):
    """A 32-frame diagnostic match may already be absent from ACT's single raw input."""
    series = None if touch is None else tactile_series(
        dict(touch=touch, gel=z["gel_force_w"], case=z["case_force_w"]))
    for event in events:
        event["same_pad_active_at_request"] = None
        t = event["read_request_t"]
        if t is not None:
            side = SIDES.index(event["touch_side"])
            event["same_pad_active_at_request"] = int(series["on"][t, side])


def state_digest(state):
    # Only a comparison fingerprint, never the measured coordinates.
    return hashlib.sha256(encoded({k: state[k] for k in ("joints", "objects", "destination")})).hexdigest()


def score_scene(base, report, row):
    scene, steps = row["seed"], row["steps"]
    path = base / f"scene_{scene}"
    require((path / "rgb.zip").exists() == (scene == 9000), "unexpected legacy sensor coverage")
    tr, goals = trace_files(path, report, row, include_pixels=scene == 9000)
    z = arrays(path / "trajectory.npz", steps)
    control = trace_checks(z, tr, goals)
    # The old evaluator stored clip files at the method level.
    check_commands(base, z, tr, row)
    touch = pads(path / "rgb.zip", steps+1) if scene == 9000 else None
    requests = {t: dict(rgb_indices=[t], touch_indices=[t]) for t in range(0, steps, PREFIX)}
    result = stages(z, goals, MODE, requests, touch)
    current_frame(result["events"], z, touch)
    metrics = result["episode"]
    read = metrics["first_read_request_t"]
    status = ("no_tactile_archive" if touch is None else "no_eligible_contact" if not result["events"]
              else "matched" if read is not None else "no_confirmed_read")
    counts = {k+"_disagreements": len(v) for k, v in result["checks"]["official_recheck_disagreements"].items()}
    ids = dict(queue="T1", task="recog07", mode=MODE, method="ACT-Tactile", seed=0, scene=scene)
    values = dict(ids, success=int(row["success"]), steps=steps, reason=row["reason"],
                  requests=len(requests), request_source="verified_executed_prefix_clock",
                  packet_hashes_available=0, pad_frames_per_side=len(touch) if touch is not None else 0,
                  tactile_evidence=status, **metrics, clipped_steps=control["clipped_steps"], **counts)
    clipping = row["action_clipping"]
    values.update(arm_clipped_steps=clipping["arm_steps"], gripper_clipped_steps=clipping["gripper_steps"],
                  max_gripper_excess=clipping["max_gripper_excess"], source=f"{BENCH}/l20/{RUNS[MODE]}/{NATIVE_TASK}/{MODE}/{path.name}",
                  official_sha256=checksum(base / "results.json"), checkpoint_sha256=report["checkpoint_sha256"],
                  trace_sha256=checksum(path / "trace.json"), trajectory_sha256=tr["files"]["trajectory.npz"],
                  goals_sha256=tr["files"]["goals.json"], reset_sha256=tr["files"]["reset.json"],
                  reset_pose_sha256=state_digest(tr["reset"]), initial_pose_sha256=state_digest(tr["initial"]),
                  rgb_zip_sha256=tr["files"].get("rgb.zip"))
    return values, [dict(ids, **event) for event in result["events"]]


def aggregate(episodes):
    require([r["scene"] for r in episodes] == list(T1) and all(
        (r["queue"], r["mode"], r["seed"]) == ("T1", MODE, 0) for r in episodes),
        "expected exactly the five original seed-0 T1 scenes")
    def total(k):
        return sum(r[k] for r in episodes)
    def known(k):
        return sum(r[k] is not None for r in episodes)
    out = dict(episodes=len(episodes), successes=total("success"), steps=total("steps"), requests=total("requests"),
               probes=total("probes"), contacted_episodes=known("first_touch_tick"),
               first_probe_correct=sum(r["first_probe_target"] == 1 for r in episodes),
               selections=known("selection_t"), selected_correct=sum(r["selection_target"] == 1 for r in episodes),
               correct_lift=total("correct_lift"), lift_without_success=total("correct_lift_without_success"),
               placement_num=sum(r["placement"] == 1 for r in episodes), placement_den=total("placement_den"),
               available_pad_episodes=sum(r["pad_frames_per_side"] > 0 for r in episodes),
               first_read_observed=known("first_read_request_t"), clipped_steps=total("clipped_steps"),
               arm_clipped_steps=total("arm_clipped_steps"), gripper_clipped_steps=total("gripper_clipped_steps"))
    for event in ("rejection", "reexploration", "repeated"):
        for suffix in ("num", "den", "unknown", "ineligible"):
            k = f"{event}_{suffix}"
            out[k] = total(k)
    return out


def build(runs, results, out):
    cv2.setNumThreads(1)
    base, report, source = nominal(runs, results, MODE)
    record = model_record(runs / BENCH, 0)
    require(record["checkpoint_sha256"] == source["checkpoint"], "wrong legacy weights")
    episodes, events = [], []
    for row in report["episodes"]:
        metrics, probes = score_scene(base, report, row)
        episodes.append(metrics)
        events.extend(probes)
    summary = aggregate(episodes)
    out.mkdir(parents=True, exist_ok=False)
    table(out / "per_episode.csv", episodes)
    table(out / "probe_events.csv", events)
    table(out / "summary.csv", [summary])
    publish(out / "source.json", dict(root=base.relative_to(runs).as_posix(), **source,
                                      model=record, workers_sha256=checksum(base / "worker_ms.json"),
                                      scorer={k: checksum(SCRIPTS / k) for k in (
                                          "adaptive_tac_score.py", "recog07_freeze_report_events.py",
                                          "recog07_freeze_report_trace.py", "timeline_recog_events.py")}))
    (out / "README.md").write_text(
        "# T1 原 ACT-Tactile s0 五场\n\n"
        "仅含 devrecog07acta 的官方终局。per_episode.csv 按回合计，probe_events.csv 按探查计。"
        "summary.csv 中 rejection、reexploration、repeated 按符合条件的事件计分。"
        "空值依相应证据列区分无适用事件与缺失，未补值。\n\n"
        "first_touch_tick 从 1 开始计 100 Hz 物理步。状态、动作、规划索引从 0 开始计 20 Hz 边界。"
        "按预测块与实发前四步逐值核验规划时钟。原记录没有请求包哈希。"
        "仅 9000 留有原始双指 PNG，双相机为 JPEG。其余四场的 no_tactile_archive 表示影像未保存。"
        "first_read_request_t 使用既有阶段评分器，same_pad_active_at_request 另核对 ACT 当前帧。"
        "这些指标不能证明模型利用了触觉。位姿摘要只用于追踪来源。\n",
        encoding="utf-8")
    finish(out)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, required=True)
    build(**vars(parser.parse_args()))
