"""Join the frozen plans to available evidence. Failures are retained even on quarantine."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .capacity import capacity_deltas
from .core import Evidence, TM, check, local, matches, parse, read_plan, sha
from .dispatch import verify_control
from .latency import online, timings
from .mechanism import collect_probes
from .offline import fr3_tables
from .paired import comparisons, summarize
from .rollouts import audit_episode, deployment
from .training import conflicts, verify_training

BAD_DATA = (ValueError, TypeError, KeyError, IndexError, AssertionError, OSError, EOFError,
            BadZipFile, AttributeError, ArithmeticError, RuntimeError)


# Stable leading columns for empty exports and partial cohorts. Additional fields
# are derived from the union of all records, including platform-specific metrics.
MODEL = "task mode seed "
EPISODE = "queue task mode seed scene "
DEMO = MODEL+"episode windows joint_rmse_mrad gripper_rmse"
COLUMNS = {
    "ledger": "kind "+EPISODE+"status issue completed executed official_success reason steps",
    "exceptions": "kind "+EPISODE+"status issue official_success reason steps",
    "training": MODEL+"checkpoint_sha256 steps train val joint_rmse_mrad gripper_rmse",
    "activity": MODEL+"step total trainable connected n_active",
    "capacity_deltas": "task seed contrast params_delta n_active_8000_delta",
    "deployment": MODEL+"status revision max_arm_mrad max_gripper",
    "evidence": "kind "+EPISODE+"file relative_path sha256 verified_bytes",
    "episodes": EPISODE+"success steps reason checkpoint_sha256 receipt_sha256",
    "unlinked_episodes": EPISODE+"success steps reason checkpoint_sha256 receipt_sha256",
    "unscored_episodes": EPISODE+"success steps reason checkpoint_sha256 receipt_sha256",
    "videos": EPISODE+"media_evidence video_sha256 video_frames",
    "contacts": EPISODE+"cap first_touch_tick read_request_t",
    "visibility": EPISODE+"t current history_supplies_position",
    "paired_keys": "queue contrast metric scene seed cluster strict diff",
    "paired_scenes": "queue contrast metric subset seed cluster n_pairs delta_pp wins ties losses",
    "reset_differences": "queue scene seed a b matches_reset matched_plans",
    "fr3_demo": DEMO, "fr3_independent": "task mode seeds episode windows joint_rmse_mrad gripper_rmse",
    "fr3_paired": "task contrast metric seeds demos delta ci95_low ci95_high",
    "fr3_summary": MODEL+"seeds demos seed_windows joint_rmse_mrad gripper_rmse",
    "probe_gradients": MODEL+"step tau space second_route full fixed gate",
    "probe_terms": MODEL+"step tau loss change_l2",
    "probe_gates": MODEL+"step gate mean std span saturated_fraction",
    "probe_trajectory": MODEL+"gate trained_steps near_constant_all_four",
    "online_gates": EPISODE+"gate axis value n mean std",
    "request_timing": EPISODE+"t compute_ms roundtrip_ms pack_ms client_ms execution_ms",
    "online_latency": "queue mode seed clock n p50 p95 over_deadline",
    "timing_cold": MODEL+"cohort device cold_start_ms",
    "timing_steady": MODEL+"cohort device phase n p50 p95",
    "timing_issues": "input_index status issue",
}


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


def encoded(v):
    return json.dumps(v, ensure_ascii=False, allow_nan=False, default=plain, sort_keys=True)


def public(row):
    return {k: v for k, v in row.items() if not k.startswith("_")}


def csv_bytes(rows, columns):
    keys = dict.fromkeys(columns)
    keys.update(dict.fromkeys(k for r in rows for k in r if not k.startswith("_")))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(keys), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: encoded(v) if isinstance(v, (dict, list, tuple)) else v
                         for k, v in public(row).items()})
    return stream.getvalue().encode()


def inventory(rows):
    counts = Counter(r["status"] for r in rows)
    planned = len(rows)
    return dict(planned=planned, executed_evidence=sum(r["executed"] for r in rows),
                completion_receipts=sum(r["completed"] for r in rows), valid=counts["valid"],
                control_receipts=sum(bool(r.get("control_received")) for r in rows),
                native_success=sum(r.get("official_success") is True for r in rows),
                native_failure=sum(r.get("official_success") is False for r in rows),
                invalid=counts["invalid"], partial=counts["partial"], missing=counts["missing"],
                unfinished=planned-counts["valid"])


def observe(folder, row):
    """Record the native outcome separately from the audit of a completed archive."""
    row.update(completed=(folder/"completed.json").is_file(), executed=False, status="missing", issue="")
    if not folder.exists():
        return
    local(folder)
    row["status"] = "partial"
    train = row["kind"] == "train"
    markers = ("train.jsonl", "resume.pt") if train else ("reset_entered.json", "reset.json",
                                                          "official.json", "results.json", "trajectory.npz")
    row["executed"] = row["completed"] or any((folder/k).is_file() for k in markers)
    row["infrastructure"] = [k for k in ("failed.json", "infrastructure.json") if (folder/k).is_file()]
    if not train:
        name = "results.json" if row["task"] == TM else "official.json"
        if (folder/name).is_file():
            doc = parse(local(folder/name).read_bytes())
            if row["task"] == TM:
                if not doc.get("episodes"):
                    row["issue"] = "no native verdict"
                    return
                doc = doc["episodes"][0]
            row.update(official_success=doc.get("success"), reason=doc.get("reason"), steps=doc.get("steps"))
    if row["infrastructure"]:
        row["issue"] = "archive requires infrastructure review"
        check(not row["completed"], "both failed and completed evidence")
    elif not row["completed"]:
        row["issue"] = "no completion receipt"


def status_error(row, err):
    if isinstance(err, FileNotFoundError):
        row.update(status="partial", issue="awaiting "+Path(err.filename or str(err)).name)
    else:
        row.update(status="invalid", issue=type(err).__name__+" "+str(err)[:260])


def evidence_index(ev, identity):
    prefix = f'{identity["task"]}/{identity["mode"]}_s{identity["seed"]}'
    if identity["kind"] == "rollout":
        prefix += "/"+str(identity["scene"])
    def location(name):
        if name.startswith("media/"):
            return "media/"+prefix+"/"+name.split("/", 1)[1]
        return identity["kind"]+"/"+prefix+"/"+name
    return [dict(**identity, file=name, relative_path=location(name), sha256=ev.checked.get(name) or ev.declared[name],
                 verified_bytes=name in ev.checked)
            for name in sorted(ev.checked.keys() | ev.declared.keys())]


def run_audit(run, timing_dirs=()):
    run = run.resolve(strict=True)
    plan = read_plan(run)
    tables = defaultdict(list)
    ledger, models, separate, verified, episodes = {}, {}, {}, {}, []
    sources, releases = {}, {}
    sequence = Counter()
    for kind, grid in (("train", plan.train), ("rollout", plan.rollout)):
        if kind == "rollout":
            for key, reasons in conflicts(models).items():
                ledger[key].update(status="invalid", issue=", ".join(sorted(reasons)))
            for key, m in models.items():
                if ledger[key]["status"] != "valid":
                    continue
                verified[key] = m
                demos, activity = separate[key]
                tables["training"].append(m)
                tables["fr3_demo"].extend(demos)
                tables["activity"].extend(activity)
            tables.update(collect_probes(plan, verified, sources, BAD_DATA))
            for key, ev in sources.items():
                identity = {k: ledger[key][k] for k in ("kind", "queue", "task", "mode", "seed")}
                tables["evidence"].extend(evidence_index(ev, identity))
        for key, job in grid.items():
            task, mode, seed = key[:3]
            folder = run/kind/task/f"{mode}_s{seed}"
            identity = dict(kind=kind, queue=job["queue"], task=task, mode=mode, seed=seed)
            if kind == "rollout":
                folder = folder/str(key[3])
                identity.update(scene=key[3])
            row = ledger[key] = dict(**identity, config_hash=job["config_hash"])
            ev = None
            if kind == "rollout":
                index = sequence[task]
                sequence[task] += 1
            try:
                observe(folder, row)
                if kind == "rollout":
                    verify_control(run/"control", row, index, folder)
                if not row["completed"]:
                    continue
                ev = Evidence(folder)
                if kind == "train":
                    m, demos, activity = verify_training(ev, plan, key)
                    if job["queue"] != "F1":
                        try:
                            release = deployment(run, m)
                        except BAD_DATA as err:
                            release = dict(task=task, mode=mode, seed=seed, status="invalid", issue=str(err)[:220])
                        if release:
                            release.setdefault("status", "valid")
                            tables["deployment"].append(release)
                            releases[key] = release
                        m["deployment_receipt"] = bool(release and release["status"] == "valid")
                    models[key] = m
                    sources[key] = ev
                    separate[key] = demos, activity
                else:
                    media = run/"media"/folder.relative_to(run/kind)
                    e, extra = audit_episode(ev, plan, key, media)
                    if not e["score_sha256"]:
                        row.update(status="partial", issue="awaiting score.json")
                        tables["unscored_episodes"].append(e)
                        continue
                    parent = verified.get(key[:3])
                    if not parent:
                        row.update(status="partial", issue="no verified training parent")
                        tables["unlinked_episodes"].append(e)
                        continue
                    matches(e, dict(checkpoint_sha256=parent["checkpoint_sha256"]), "deployed model")
                    if task == TM:
                        matches(e, dict(split_sha256=parent["split_sha256"]), "deployment split")
                    release = releases.get(key[:3])
                    if release:
                        check(release["status"] == "valid", "invalid deployment receipt")
                        matches(e, dict(revision=release["revision"]), "deployment revision")
                    e["deployment_receipt"] = parent["deployment_receipt"]
                    episodes.append(e)
                    for name, data in extra.items():
                        tables[name].extend(dict(**identity, **r) for r in data)
                row.update(status="valid", issue="")
            except BAD_DATA as err:
                status_error(row, err)
            finally:
                if ev and key not in sources:
                    tables["evidence"].extend(evidence_index(ev, identity))
    tables["ledger"] = list(ledger.values())
    tables["episodes"] = episodes
    tables["capacity_deltas"] = capacity_deltas(verified)
    tables["exceptions"] = [r for r in tables["ledger"] if r["status"] in ("invalid", "partial")
                            or r.get("infrastructure_reviews") or r.get("official_success") is False]
    tables["videos"] = [{k: e.get(k) for k in ("queue", "task", "mode", "seed", "scene", "steps", "success",
                         "receipt_sha256", "score_sha256", "media_evidence", "video_sha256", "video_frames",
                         "native_frames")} for e in episodes]
    tables["summary"] = summarize(episodes)
    tables["online_latency"] = online(tables["request_timing"])
    tables.update(timings(run, timing_dirs, verified, BAD_DATA))
    tables.update(comparisons(episodes, plan))
    tables.update(fr3_tables(tables["fr3_demo"]))
    for name in ("training", "deployment", "evidence", "activity", "unlinked_episodes",
                 "contacts", "visibility", "online_gates", "unscored_episodes"):
        tables.setdefault(name, [])
    coverage = {kind: inventory([r for r in tables["ledger"] if r["kind"] == kind])
                for kind in ("train", "rollout")}
    tables["coverage"] = [dict(kind=kind, queue=q, **inventory([r for r in tables["ledger"]
                          if r["queue"] == q and r["kind"] == kind])) for kind, queues in
                          (("train", ["T1", "U1", "F1"]), ("rollout", ["T1", "T2", "U1"])) for q in queues]
    deploy_errors = sum(r["status"] == "invalid" for r in tables["deployment"])
    timing_errors = sum(r["status"] == "invalid" for r in tables["timing_issues"])
    cohorts = defaultdict(list)
    for row in tables["timing_cold"]:
        cohorts[row["cohort"]].append(row["mode"])
    probes = Counter(r["status"] for r in tables["probe_coverage"])
    media = Counter(e["media_evidence"] for e in episodes)
    primary = [r for r in tables["paired"] if r["primary"] and r["seed"] == "all"]
    report = dict(run_id=run.name, plan_sha256=plan.hashes, counts=coverage,
                  evidence=dict(video=dict(media), checkpoint_bytes_verified=sum(m["local_model_hash"]
                                for m in verified.values()), order_bytes_verified=sum(m["local_order_hash"]
                                for m in verified.values()), deployed_models_verified=sum(
                                r["status"] == "valid" for r in tables["deployment"])),
                  primary_grid_complete=any(r["subset"] == "all" and r["pairs"] == r["planned"] for r in primary),
                  probes=dict(planned=len(tables["probe_coverage"]), valid=probes["valid"],
                              missing=probes["missing"], invalid=probes["invalid"]),
                  timing_cohorts=dict(cohorts),
                  complete=all(c["unfinished"] == 0 for c in coverage.values()) and not probes["missing"]
                  and not tables["timing_issues"] and not media["no_decode_receipt"]
                  and not probes["invalid"] and not deploy_errors,
                  invalid=sum(c["invalid"] for c in coverage.values())+probes["invalid"]+deploy_errors+timing_errors,
                  primary=primary,
                  t2_target_slot_counts=plan.protocol["t2_slot_counts"],
                  fr3_seed0_quartets={task: all((task, mode, 0) in verified for mode in modes)
                                      for task, modes in plan.protocol["task_modes"].items()
                                      if task not in (TM, "univtac_grasp_classify")},
                  method=dict(success="Official complete task only. Unknown outcomes never become failures.",
                              uncertainty=plan.protocol["uncertainty"],
                              paired="Match seed in scene, average within scene, then equal cluster weight.",
                              strict=plan.protocol["strict"],
                              latency="Live percentiles use all verified requests. Compare synchronized replay "
                              "only within one timing cohort. Component scopes overlap and cannot be added.",
                              seed_spread="Sample SD across available per-seed scene means, descriptive only.",
                              probes="Span <= 0.01 labels a near-constant probe. Main-effect shares use "
                              "three tau by eight training windows by sixteen positions. No contact attribution.",
                              fr3="Offline expert commands only. Pooled SSE, "
                              "mrad and native gripper fraction. Resample whole demos with fixed matched seeds.",
                              limits="Small development samples. Partial pairs are descriptive. No third target slot "
                              "in T2. Pixel evidence uses remote annotations. Checkpoint identity uses receipt "
                              "digests unless local_model_hash is true. Timing reports are optional inputs."))
    return report, tables


def publish(run, out, report, tables, compare=None):
    out = out.absolute()
    check(not out.exists() and not out.is_symlink(), "output must be a new directory")
    local(out)
    check(not any(out.is_relative_to(run.resolve()/p) for p in ("train", "rollout", "cache", "media")),
          "cannot write inside source artifacts")
    out.mkdir(parents=True)
    outputs = {}
    for name, rows in sorted(tables.items()):
        p = out/(name+".csv")
        with p.open("xb") as f:
            f.write(csv_bytes(rows, COLUMNS.get(name, "").split()))
        outputs[p.name] = dict(rows=len(rows), sha256=sha(p))
    report["outputs"] = outputs
    if compare:
        changed = [name for name, rec in outputs.items()
                   if not (compare/name).is_file() or sha(local(compare/name)) != rec["sha256"]]
        try:
            prior = parse(local(compare/"audit.json").read_bytes())
            prior.pop("changed_tables", None)
            if encoded(prior) != encoded(report):
                changed.append("audit.json")
        except BAD_DATA:
            changed.append("audit.json")
        report["changed_tables"] = changed
    with (out/"audit.json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=plain, allow_nan=False)
        f.write("\n")
    with (out/"SHA256SUMS").open("x") as f:
        for name in sorted([*outputs, "audit.json"]):
            f.write(f"{sha(out/name)}  {name}\n")
