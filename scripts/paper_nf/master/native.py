"""Freeze lightweight evidence from native external attempts, without loading policies.

Run on authorized CPU storage only. The public builder reads the resulting CSVs,
not the private sensor folders. Source files and reset observations stay untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adaptive_audit.paired import reset_delta
from adaptive_audit.stages import decision_timing
from collect import output_path, verified
from inventory import (BENCH, ORIGIN, TM, UNI, VT, check, digest, dumps,
                       equal, files_ok, index, read, rows, write)
from paper_nf.A.legacy import nominal
from paper_nf.B.episodes import add_recog
from recog07_freeze_report_events import behavior
from recog07_freeze_report_trace import arrays

METHODS = ("V", "D", "NF", "Full")


def text(v):
    return "" if v is None else str(v)


def model_state(x, task):
    if task == UNI:
        return {("joints" if k == "q" else k): x[k] for k in ("item", "orange", "green", "q")}
    return {f"{stage}_{k}": x[stage][k] for stage in ("reset", "initial")
            for k in ("objects", "destination", "joints")}


def initial_pairs(original, prior, native, raw=None):
    task, key = prior["task"], prior["book"]
    for mode in METHODS:
        root = original / "rollout" / task / (mode + "_s" + prior["seed"]) / prior["scene"]
        receipt = read(root / "completed.json")
        f = "reset.json" if task == UNI else "trace.json"
        check(digest(root / f) == receipt.get("hashes", receipt.get("sha256"))[f], key)
        delta = reset_delta(model_state(read(root / f), task), model_state(native, task))
        pair = dict(book=key, queue=prior["queue"], seed=prior["seed"], scene=prior["scene"],
                    external=prior["policy"], internal=mode, physical=int(not any(delta.values())),
                    agent_equal=None, wrist_equal=None, left_equal=None, right_equal=None,
                    comparability="no comparable raw digest", **delta)
        if raw is not None:
            file = root / "frames.json"
            check(digest(file) == receipt["sha256"]["frames.json"], root.name)
            first = read(file)[0]["sha256"]
            check(raw.keys() == first.keys(), key)
            for name, k in zip(("agent", "wrist", "left", "right"),
                               ("agentview", "wristview", "gsmini_left", "gsmini_right")):
                pair[name+"_equal"] = int(raw[k] == first[k])
            pair["comparability"] = "first raw frame only; different policy input formats"
        yield pair


def univtac(runs, ref, entry):
    z = ref[entry["scene"], entry["policy"]]
    equal(entry, z, "reason steps")
    check(z["weights_sha256"] == entry["checkpoint_sha256"] and
          z["result_sha256"] == entry["receipt_sha256"] and
          z["trace_sha256"] == entry["trajectory_sha256"] and
          z["success"] == str(int(entry["success"] == "True")), entry["book"])
    base = runs / entry["evidence"]
    reset = read(base / "reset.json")
    check(z["choice"] == reset["choice"] and z["first_correct"] == str(int(z["first_pad"] == z["goal"])),
          entry["book"])
    for name in ("q", "item", "orange", "green"):
        np.testing.assert_array_equal(reset[name], [float(z[f"reset_{name}_{i}"]) for i in range(len(reset[name]))])
    episode = {k: z[k] for k in ("choice", "goal", "first_pad", "first_pad_state", "first_correct",
                                 "strict_all", "strict_second", "plan_correct", "wrong_then_success")}
    episode.update(stage="success" if int(z["success"]) else "official_failure",
                   continuous=z["strict_all"], all_mae_mrad=z["all_mae"],
                   requests=read(base / "result.json")["replans"])
    return reset, episode


def recap(entry, metrics, events, objects, slot):
    """Use the already frozen scoring choices, with ACT's actual single-image context."""
    decision_timing(events, metrics)
    record = dict(entry)
    record.update(metrics)
    record.update(target_slot=slot, mode=entry["policy"], success=int(entry["success"] == "True"))
    e = {k: text(v) for k, v in record.items()}
    probes = [{k: text(v) for k, v in ev.items()} for ev in events]
    lifts = {v["cap"]: text(v["lift_i"]) for v in objects}
    extra, _ = add_recog(e, probes, dict(lifts, score_sha256=entry["score_sha256"]))
    for key in ("discontinuities", "first_jump_t", "peak_joint_step_mrad", "peak_l2_step_mrad",
                "finger_mae_mm", "opening_mae_mm"):
        extra[key] = e[key]
    return extra


def old_recog(runs, entry, legacy, slot):
    folder = runs / entry["evidence"]
    row = legacy[entry["scene"],]
    tr = read(folder / "trace.json")
    equal(row, entry, "steps scene checkpoint_sha256 trajectory_sha256 reset_sha256")
    check(int(row["success"]) == int(entry["success"] == "True"), entry["book"])
    # Recover whole-episode object lift clocks from the very same measured trajectory.
    n = int(row["steps"])
    requests = {t: dict(rgb_indices=[t], touch_indices=[t]) for t in range(0, n, 4)}
    _, _, objects = behavior(arrays(folder / "trajectory.npz", n), "act_tactile", requests=requests)
    contacts = [e for e in rows(legacy["events"]) if e["scene"] == entry["scene"]]
    def as_int(v):
        return int(v) if v != "" else None
    stats = dict(row)
    for k in ("first_touch_tick", "selection_target", "selection_after_read", "tactile_path"):
        stats[k] = as_int(row[k])
    for ev in contacts:
        for k in ("next_motion_request_t", "read_request_t", "reexploration"):
            ev[k] = as_int(ev[k])
    episode = recap(entry, stats, contacts, objects, slot)
    episode.update(requests=int(row["requests"]), tactile_evidence=row["tactile_evidence"])
    if row["tactile_evidence"] == "no_tactile_archive":
        episode["read_status"] = "unrecorded"
    return tr, episode


def current(out, job, row, protocol, pre, model):
    summary = verified(out, job)
    equal(summary, model, "checkpoint_sha256 config_hash")
    book = row["book"]
    base = out / output_path(job)
    rec = read(base / "completed.json")
    raw = read(base / "results.json")
    score = read(out / "media" / book / "score.json")
    check(rec["scenes_sha256"] == protocol["scenes_sha256"] and
          rec["preflight_sha256"] == pre and rec["geometry"]["matches"]
          and not any(score["checks"]["official_recheck_disagreements"].values()), book)
    native, = raw["episodes"]
    check(native["success"] is rec["success"] and native["goal_status"]["success"] is rec["success"]
          and native["steps"] == rec["steps"] and not native["perturbation"]["enabled"]
          and raw["seeds"] == [job["scene"]] and raw["train_seed"] == job["seed"]
          and raw["replan_every_steps"] == 4 and raw["max_steps"] == 552, book)
    equal(rec, score["episode"], "seed scene mode steps success reason checkpoint_sha256")
    row.update(source="new", success=str(rec["success"]), reason=rec["reason"], steps=rec["steps"],
               revision=rec["revision"], reset_sha256=rec["sha256"]["reset.json"], sensors="four lossless RGB",
               job_sha256=rec["job_sha256"], preflight_sha256=pre, evidence=output_path(job).as_posix())
    for k in ("native", "score", "receipt", "trajectory", "sensor_index", "video"):
        row[k+"_sha256"] = summary[k+"_sha256"]
    row.update(video_frames=summary["frames"])
    slot = rec["geometry"]["target_slot"]
    ep = recap(row, score["episode"], score["events"], score["objects"], slot)
    ep.update(requests=summary["requests"], tactile_evidence="current_only")
    costs = []
    for req in read(base / "requests.json"):
        costs.append(dict(book=book, queue=row["queue"], seed=row["seed"], scene=row["scene"],
                          t=req["t"], latency_ms=req["latency_ms"], roundtrip_ms=req["roundtrip_ms"],
                          executed=req["executed"], prediction_sha256=req["prediction_sha256"]))
    check(len(costs) == summary["requests"], book)
    return score, ep, costs


def rgb_references(results, runs):
    """These controls are not eligible entries in the VT work list."""
    for mode, method in (("act", "ACT-RGB"), ("diffusion", "DP-RGB")):
        folder, report, source = nominal(runs, results, mode)
        digest_weight = digest(runs / BENCH / "policy/rgb01/recog/07" / (mode + "_s0") / "model.safetensors")
        check(digest_weight == report["checkpoint_sha256"], mode)
        for e in report["episodes"]:
            yield dict(queue="T1", task=TM, mode=method, seed=0, scene=e["seed"], success=int(e["success"]),
                       steps=e["steps"], reason=e["reason"], checkpoint_sha256=digest_weight,
                       evidence=source["receipt"], score_sha256=source["sha256"])
    for e in rows(results / VT / "uni_scenes.csv"):
        if e["method"] in ("ACT-RGB", "DP-RGB"):
            yield dict(queue="U1", task=UNI, mode=e["method"], seed=0, scene=e["scene"], success=e["success"],
                       steps=e["steps"], reason=e["reason"], checkpoint_sha256=e["weights_sha256"],
                       evidence=VT + "/uni_scenes.csv", score_sha256=e["result_sha256"])


def extract(inputs, runs, results, legacy, out, allow_partial=False):
    frozen = inputs / "locked"
    ext = inputs / "external"
    protocol = read(frozen / "frozen_plan.json")
    files_ok(frozen, protocol["inventory"], protocol["inventory"])
    pre = digest(inputs / "preflight01.json")
    jobs = index(protocol["allowed"], "book")
    known = index(rows(frozen / "external_inventory.csv"), "book")
    labels = index(rows(frozen / "checkpoint_manifest.csv"), "task", "mode", "seed")
    ref = index(rows(results / VT / "uni_scenes.csv"), "scene", "method")
    layouts = {r["scene"]: r["target_slot"] for r in
               read(results / ORIGIN / "data/scenes.json")["scenes"]}
    prior = index(rows(legacy / "per_episode.csv"), "scene")
    prior["events"] = legacy / "probe_events.csv"
    extras, episodes, timings, pairs = [], [], [], []
    for (book,), r in known.items():
        if r["source"] == "missing_weight":
            continue
        raw = None
        if r["source"] == "confirmed_missing":
            if allow_partial:
                # A media receipt may arrive while a diagnostic read is in progress.
                # Admit only the intersection of the two sealed CPU outputs.
                visibility = (inputs.parent / "A/visibility" if book == protocol["allowed"][0]["book"]
                              else inputs / "current")
                if not all((src / book / "READY").is_file() for src in (ext / "media", visibility)):
                    continue
            x, ep, costs = current(ext, jobs[book,], r, protocol, pre, labels[r["task"], r["policy"], r["seed"]])
            raw = x["first"]["raw"]
            timings.extend(costs)
            extras.append(r)
        elif r["task"] == TM:
            x, ep = old_recog(runs, r, prior, layouts[int(r["scene"])])
        else:
            x, ep = univtac(runs, ref, r)
        pairs.extend(initial_pairs(runs / ORIGIN, r, x, raw))
        model = labels[r["task"], r["policy"], r["seed"]]
        check(model["checkpoint_sha256"] == r["checkpoint_sha256"], book)
        if r["source"] == "new":
            check(x["episode"]["mode"] == "act_tactile", book)
            check(x["episode"]["normalization_sha256"] == model["norm"], book)
        ep.update({k: r[k] for k in ("book", "queue", "task", "seed", "scene", "steps", "reason",
                                      "checkpoint_sha256", "receipt_sha256", "score_sha256",
                                      "trajectory_sha256", "revision")})
        ep.update(mode=r["policy"], config_hash=model["config_hash"], protocol_id=r["protocol"],
                  noise_id=r["noise"], model_version=model["version"], scene_seed=r["scene"],
                  train_split_sha256=model["split_sha256"], rollout_split_sha256="",
                  success=int(r["success"] == "True"), source=r["source"])
        ep["status"] = "valid_success" if ep["success"] else ("valid_timeout" if ep["reason"] in ("policy time limit", "time_out", "step_limit")
                                                            else "valid_failure")
        episodes.append(ep)
    if not allow_partial:
        check(len(extras) == len(jobs) == len(list((ext / "permits").glob("*.json"))) ==
              len(list((ext / "finals").glob("*.json"))) == 55, "missing/extra attempts")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "external_episodes.csv", episodes)
    write(out / "external_receipts.csv", extras)
    write(out / "external_requests.csv", timings)
    write(out / "external_resets.csv", pairs)
    write(out / "rgb_reference.csv", list(rgb_references(results, runs)))
    dumps(out / "evidence.json", dict(partial=allow_partial, new=len(extras),
                                      plan=digest(frozen / "frozen_plan.json"),
                                      hashes={p.name: digest(p) for p in sorted(out.glob("*.csv"))}))
    print("Verified", len(episodes), "external episodes,", len(pairs), "physical comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "runs", "legacy", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("docs/results"))
    p.add_argument("--allow-partial", action="store_true", help="inspect the completed subset only")
    a = p.parse_args()
    extract(a.inputs, a.runs, a.results, a.legacy, a.out, a.allow_partial)
