"""Historical external evidence and static weight eligibility. No live jobs or dispatch state."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from adaptive_tac_scenes import NATIVE_TASK, T1, T2, TASK
from paper_nf.A.contract import MODE, SEEDS, key
from paper_nf.A.legacy import DEV, RESULTS, RUNS, finish, nominal, rows, table, trace_files
from paper_nf.A.weights import VT, recog_models, uni_models
from scripts import report_vt_baselines_uni as uni
from scripts.report_vt_baselines_common import POLICIES
from tacmind_rollout import checksum, read, require


def video(runs, results, queue, scene, policy, steps):
    if queue == "T1":
        path = f"isaac_visual_diagnosis/recog_07/seed_{scene}/{policy}/overview.mp4"
        if scene != 9000:
            return dict(video=None, video_sha256=None)
    else:
        path = f"casr_main_experiments/videos/univtac_grasp_classify/seed_{scene}/{policy}.mp4"
    if queue == "U1" and policy.endswith("_tactile"):
        name = f"{scene}_{policy}/combined.mp4"
        entry, = [r for r in rows(results / VT / "video_files.csv") if r["file"] == name]
        path = f"{VT}/uni/videos/{name}"
    else:
        entry, = [r for r in rows(results / DEV / "media_checks.csv") if r["path"] == "runs/"+path]
    require(int(entry["decoded"]) == steps+1 and entry["sha256"] == checksum(runs / path), "video mismatch")
    return dict(video=path, video_sha256=entry["sha256"])


def t1(runs, results):
    for mode in RUNS:
        base, report, source = nominal(runs, results, mode)
        vt = mode == MODE
        method = "ACT-Tactile" if vt else uni.RGB[mode]
        ref, = [r for r in rows(results / DEV / "main_results.csv") if r["task"] == NATIVE_TASK
                and r["policy"] == mode and r["train_seed"] == "0"]
        wins = [r["seed"] for r in report["episodes"] if r["success"]]
        require([r["seed"] for r in report["episodes"]] == list(T1) and int(ref["n"]) == len(T1)
                and int(ref["successes"]) == len(wins) and list(map(int, ref["success_scenes"].split())) == wins
                and source["checkpoint"] == ref["checkpoint_sha256"], "different historical results")
        for row in report["episodes"]:
            scene, n = row["seed"], row["steps"]
            path = base / f"scene_{scene}"
            tr, _ = trace_files(path, report, row)
            require(("rgb.zip" in tr["files"]) == (scene == 9000), "unexpected historical images")
            yield dict(queue="T1", task=TASK, method=method, mode=mode, cohort="VT" if vt else "RGB",
                       seed=0, scene=scene, success=int(row["success"]), reason=row["reason"], steps=n,
                       requests=(n+3)//4, choice=None, goal=None, first_pad=None, first_correct=None,
                       strict_all=None, all_mae=None, wrong_then_success=None, plan_correct=None,
                       path=path.relative_to(runs).as_posix(), receipt=source["receipt"].removeprefix("runs/"),
                       receipt_sha256=source["sha256"], weights_sha256=source["checkpoint"],
                       trajectory_sha256=tr["files"]["trajectory.npz"], sensor_sha256=tr["files"].get("rgb.zip"),
                       request_index_sha256=None, trace_sha256=checksum(path / "trace.json"),
                       current_visibility="unverified_lossy_rgb" if scene == 9000 else "unverified_no_images",
                       **video(runs, results, "T1", scene, mode, n))


def packets(folder, result, catalog):
    """Join the final U1 audit to the recorded request index, without reprocessing video."""
    case = folder.name
    evidence, = [r for r in rows(catalog / "uni_evidence.csv") if r["case"] == case]
    index = read(folder / "requests.json")
    logs = [r for r in rows(catalog / "uni_packets.csv") if r["case"] == case]
    times = list(range(0, result["steps"], 8))
    require(evidence["requests_json_sha256"] == checksum(folder / "requests.json") == result["files"]["requests.json"]
            and evidence["rgb_zip_sha256"] == result["files"]["rgb.zip"]
            and evidence["result_json_sha256"] == checksum(folder / "result.json")
            and evidence["weights_sha256"] == result["checkpoint"]
            and evidence["trajectory_npz_sha256"] == result["files"]["trajectory.npz"]
            and int(evidence["frames_per_sensor"]) == result["steps"]+1
            and int(evidence["plans"]) == len(index) == len(times) == len(logs)
            and [int(r["step"]) for r in logs] == times, "U1 audit differs from request clock")
    for t, item in zip(times, logs):
        seed = hashlib.sha256(f'0/{uni.TASK}/{result["scene"]}/{t}/rgb_dev'.encode()).digest()
        require(index[f"{t:04d}.npz"] == item["request_sha256"]
                and int(item["rng"]) == int.from_bytes(seed[:4], "little")
                and int(item["observation_frames"]) == 1+result["prefix_start"]
                and all(float(item[k+"_feature_var_min"]) > 0 for k in ("left", "right")),
                "U1 packet mismatch")


def u1(runs, results):
    catalog = results / VT
    scenes = rows(catalog / "uni_scenes.csv")
    for cohort, mode, method, _, sim in uni.jobs(runs, runs / VT):
        if cohort not in ("VT", "RGB"):
            continue
        vt = cohort == "VT"
        policy = mode+"_tactile" if vt else mode
        complete = read(sim / "complete.json")
        if vt:
            require(len(complete["results"]) == complete["episodes"] == 10, "incomplete U1 VT batch")
        else:
            require(complete["plan"] == checksum(sim / "plan.json")
                    and (sim / "exit_code").read_text().strip() == "0", "incomplete U1 RGB batch")
        for scene, choice in uni.CHOICE.items():
            path = sim / f"{scene}_{policy}"
            ref, = [r for r in scenes if r["method"] == method and int(r["scene"]) == scene]
            r = read(path / "result.json")
            require(ref["cohort"] == cohort and r == complete["results"][path.name] and r["task"] == uni.TASK
                    and r["choice"] == choice and r["goal"] == uni.GOAL[choice] and r["policy"] == policy and r["scene"] == scene
                    and r["train_seed"] == 0 and r["clock_hz"] == 60 and r["max_steps"] == 300
                    and r["force"] is False and r["contact_initialization"] == "official pre_move"
                    and ref["path"] == path.relative_to(runs).as_posix() and ref["weights_sha256"] == r["checkpoint"]
                    and ref["result_sha256"] == checksum(path / "result.json")
                    and ref["trace_sha256"] == r["files"]["trajectory.npz"] == checksum(path / "trajectory.npz"),
                    "U1 receipt mismatch")
            if vt:
                require(r["prefix_start"] == int(mode == "diffusion") and r["physical_hz"] == 120, "U1 clock")
                packets(path, r, catalog)
            with np.load(path / "trajectory.npz", allow_pickle=False) as f:
                z = dict(f)
            scored = uni.replay(z, r["goal"], int(mode == "diffusion"), r["reason"])
            fields = ("success", "reason", "steps", "first_pad", "first_correct", "strict_all",
                      "wrong_then_success", "plan_correct", "all_mae")
            require(all(str(scored[k]) == ref[k] for k in fields if k != "all_mae")
                    and np.isclose(float(ref["all_mae"]), scored["all_mae"], rtol=1e-12, atol=1e-12)
                    and scored["success"] == r["success"] and scored["steps"] == r["steps"]
                    and len(z["predicted"]) == r["replans"], "U1 terminal replay mismatch")
            yield dict(queue="U1", task=uni.TASK, method=method, mode=policy, cohort=cohort,
                       seed=0, scene=scene, requests=r["replans"], choice=choice, goal=r["goal"],
                       **{k: scored[k] for k in fields}, path=ref["path"], receipt=ref["path"]+"/result.json",
                       receipt_sha256=ref["result_sha256"], weights_sha256=ref["weights_sha256"],
                       trajectory_sha256=ref["trace_sha256"], sensor_sha256=r["files"]["rgb.zip"],
                       request_index_sha256=r["files"].get("requests.json"), trace_sha256=None,
                       current_visibility=None, **video(runs, results, "U1", scene, policy, r["steps"]))


def eligibility(models, episodes):
    weights = {(m["task"], m["method"], m["seed"]): m["weights_sha256"] for m in models}
    history = {}
    expected = {(TASK, "ACT-Tactile", s) for s in SEEDS}
    expected.update((task, method, 0) for task in (TASK, uni.TASK) for method in uni.RGB.values())
    expected.update((uni.TASK, method, 0) for method in POLICIES.values())
    require(set(weights) == expected and len(weights) == len(models), "unexpected or duplicate weights")
    for e in episodes:
        k = e["task"], e["method"], e["seed"]
        episode = (*k, e["scene"])
        require(episode not in history and e["seed"] == 0 and k in weights and weights[k] == e["weights_sha256"]
                and e["scene"] in (T1 if e["task"] == TASK else uni.CHOICE)
                and e["cohort"] == ("VT" if e["method"] in POLICIES.values() else "RGB")
                and e["success"] in (0, 1),
                "unmatched or duplicate historical episode")
        history[episode] = e
    require(len(history) == 35, "incomplete history")
    result = []
    for queue, task, scenes in (("T1", TASK, T1), ("T2", TASK, T2), ("U1", uni.TASK, uni.CHOICE)):
        for mode, method in POLICIES.items():
            for seed in SEEDS:
                w = weights.get((task, method, seed))
                for scene in scenes:
                    old = history.get((task, method, seed, scene))
                    if old:
                        disposition = "historical_terminal"
                    elif w:
                        require(task == TASK and mode == "act" and key(seed, scene)["group"] == queue,
                                "unexpected new external key")
                        disposition = "original_candidate"
                    else:
                        disposition = "native_weight_unverified"
                    result.append(dict(queue=queue, task=task, mode=mode+"_tactile", method=method,
                                       seed=seed, scene=scene, checkpoint_sha256=w, disposition=disposition,
                                       historical_success=old["success"] if old else None,
                                       historical_receipt=old["receipt"] if old else None))
    require(Counter(r["disposition"] for r in result) ==
            dict(historical_terminal=15, original_candidate=55, native_weight_unverified=80), "coverage mismatch")
    return result


def summaries(episodes, catalog):
    for queue, method in sorted({(e["queue"], e["method"]) for e in episodes}):
        group = [e for e in episodes if (e["queue"], e["method"]) == (queue, method)]
        require([e["scene"] for e in group] == list(T1 if queue == "T1" else uni.CHOICE),
                "incomplete or repeated historical keys")
        wins = sum(e["success"] for e in group)
        fields = ("rough_n", "rough_success", "rough_first_correct", "plain_n", "plain_success",
                  "plain_first_correct", "balanced_first", "strict_all", "mae_median_mrad")
        extra = dict.fromkeys(fields)
        if queue == "U1":
            values = uni.summary(group)
            ref, = [r for r in catalog if r["method"] == method]
            for k in fields:
                require(np.isclose(float(ref[k]), values[k], rtol=1e-12, atol=1e-12), "U1 summary mismatch")
                extra[k] = values[k]
        yield dict(queue=queue, method=method, cohort=group[0]["cohort"], seed=0, successes=wins,
                   n=len(group), success_rate=wins/len(group), scenes=len(group),
                   success_scenes=" ".join(str(e["scene"]) for e in group if e["success"]), **extra)


def build(runs, results, out):
    models = recog_models(runs, results) + uni_models(runs, results)
    episodes = [*t1(runs, results), *u1(runs, results)]
    scope = eligibility(models, episodes)
    summary = list(summaries(episodes, rows(results / VT / "uni_summary.csv")))
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("checkpoint_manifest", models), ("per_episode", episodes),
                       ("eligibility", scope), ("main_results", summary)):
        table(out / (name+".csv"), data)
    (out / "README.md").write_text(
        "# 外部历史静态快照\n\n逐场与汇总只含原有官方终局。路径相对 runs 根目录。"
        "RGB 为历史对照，DPX 为内部方法，均不计入 VT。\n\n"
        "eligibility.csv 仅表明本轮派发前的权重与历史覆盖。55 个 original_candidate 的后续状态只查主控账本。"
        "缺权重不计失败。旧 T1 双路原图均未核验。U1 两 VT 仅有 s0，跨方法按场景对照，未假定复位相同。\n",
        encoding="utf-8")
    finish(out)
    print("EXTERNAL_HISTORY_OK", len(models), len(episodes), Counter(r["disposition"] for r in scope))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build(args.runs, args.results, args.out)
