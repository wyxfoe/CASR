"""Collect already issued Recog 07 records. No renderer, worker, or policy is started."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.adaptive_audit.core import array_sha, matches
from scripts.adaptive_audit.rollouts import noise_digest
from scripts.adaptive_audit.stages import stages

from .current import POSE as POSE_FIELDS, verified_rows
from .core import (ADAPTIVE, CURRENT, NEW, OLD, PAPER, PARAMS, PLAN, RESULTS, SCENES, SEEDS, TASK,
                   check, digest, ident, key, long_indices, new_output, parent, queue,
                   read_json, rows, seal, sha, short_indices, unique, verified, write, write_json)

CATEGORIES = ("rejection", "reexploration", "repeated", "new_motion_after_read")
NUM_FIELDS = ("first_touch_tick first_read_request_t first_fusion_read_t tactile_path first_probe_target "
              "selection_target selection_t selection_request_t selection_after_read no_clear_selection "
              "early_target target_given_read probes ambiguous_probes first_rejection_confirm_i "
              "first_rejection_request_t first_next_motion_t first_next_motion_request_t target_lift_i "
              "correct_lift geometry_i released_i stable_i placement correct_lift_without_success continuous "
              "discontinuities first_jump_t").split()
STAGE_FIELDS = NUM_FIELDS + ["first_probe", "selection", "selection_source", "selection_timing", "arm_mae_mrad"]
CONTACT_FIELDS = ("event cap ambiguous first_touch_tick confirm_tick last_tick image_status touch_frame "
                  "touch_confirm_frame read_request_t withdrawal_i withdrawal_confirm_i withdrawal_request_t "
                  "next_cap next_motion_t next_motion_request_t attempt_t lift_i").split() + list(CATEGORIES)


def variant(mode):
    return dict(parent_mode=parent(mode),
                visual_sampling="short" if mode.endswith("_SHORT") else "current" if mode in CURRENT else "long",
                spatial_rule="avg" if mode.endswith("_SPAVG") else "intact")


def origin(mode):
    return "baseline" if mode in OLD else "table3" if mode in CURRENT else "st44_45"


def validate_variant(r, mode, *, require=False):
    if mode in NEW:
        target = dict(ablation_id=mode, **variant(mode))
        if require or target.keys() & r.keys():
            matches(r, target, "ablation identity")
    if mode in CURRENT and "ablation_id" in r:
        check(r["ablation_id"] == mode, "wrong Current ablation")
    if "parent_mode" in r:
        check(r["parent_mode"] == parent(mode), "wrong parent")


def poses(tr):
    """Match the archived strict reset definition, ignoring quaternion sign and signed zero."""
    result = {}
    for when in ("reset", "initial"):
        for name, shape in (("joints", (9,)), ("objects", (3, 13)), ("destination", (13,))):
            data = np.array(tr[when][name], dtype="<f8")
            check(data.shape == shape and np.isfinite(data).all(), f"bad pose {when}/{name}")
            if name != "joints":
                data = data[..., :7].reshape(-1, 7).copy()
                for q in data[:, 3:]:
                    check(abs(np.linalg.norm(q) - 1.) < 1e-5, "invalid quaternion")
                    if q[np.argmax(abs(q))] < 0:
                        q *= -1
            data[data == 0] = 0
            result[f"{when}_{name}_sha256"] = array_sha(data)
    return result


def model(root, mode, seed, deploy_root=None):
    identity = dict(task=TASK, mode=mode, seed=seed)
    folder = root / "train" / TASK / f"{mode}_s{seed}"
    complete = folder / "completed.json"
    done = read_json(complete)
    hashes = done["sha256"]
    manifest = verified(folder / "manifest.json", hashes["manifest.json"])
    for d in (done, manifest):
        matches(d, {**identity, "steps": 8000, "params": PARAMS[parent(mode)],
                    "train": 20933, "val": 2318}, "training endpoint")
        validate_variant(d, mode, require=True)
    if mode in NEW:
        check(done["protocol_sha256"] == manifest["protocol_sha256"]
              and done["sensor_sha256"] == manifest["sensor_sha256"], "ST protocol or sensor changed")
    check(done["optimizer_steps"] == 8000 and manifest["batch"] == 128, "wrong training budget")
    fields = ("git", "config_hash", "split_sha256", "cache_sha256", "init_sha256")
    matches(done, {k: manifest[k] for k in fields + ("stats_sha256",)}, "training identity")
    if mode in NEW and (root / "control/protocol.json").is_file():
        protocol = verified(root / "control/protocol.json", done["protocol_sha256"])
        check(done["git"] == protocol["training_revision"] and done["split_sha256"] == protocol["split_sha256"]
              and done["cache_sha256"] == protocol["banks"][variant(mode)["visual_sampling"]],
              "ST training protocol changed")
    result = dict(**identity, **variant(mode), source=origin(mode), steps=done["steps"], batch=manifest["batch"],
                  params=done["params"], **{k: done[k] for k in fields}, checkpoint_sha256=hashes["model.pt"],
                  receipt_sha256=digest(complete), manifest_sha256=hashes["manifest.json"],
                  protocol_sha256=manifest["protocol_sha256"], sensor_sha256=manifest["sensor_sha256"],
                  order_sha256=hashes["order.npy"], **{f"{k}_digest": done["streams"][k] for k in
                                                       ("order", "tau", "noise")},
                  **{f"stats_{k}": done["stats_sha256"][k] for k in ("cm", "cs", "ym", "ys")},
                  deploy_receipt_sha256=None, inference_git=None, arm_max_mrad=None, grip_max=None)
    check(all(sha(v) for k, v in result.items() if v is not None and
              (k.endswith(("_sha256", "_digest")) or k.startswith("stats_") or k == "config_hash")),
          "invalid model digest")
    path = (deploy_root or root / "control") / f"deploy_{TASK}_{mode}_s{seed}.json"
    if path.is_file():
        replay = read_json(path)
        matches(replay, dict(**identity, valid=True, bank_sha256=result["cache_sha256"],
                             checkpoint_sha256=result["checkpoint_sha256"], train_revision=done["git"]),
                "deployment identity")
        validate_variant(replay, mode, require=True)
        if mode in NEW:
            check(replay["revision"] == done["git"] and replay["mixed"]["observer_exact"]
                  and replay["mixed"]["valid"] and replay["protocol_sha256"] == result["protocol_sha256"],
                  "unverified ST deployment")
        if "protocol_sha256" in replay:
            check(replay["protocol_sha256"] == result["protocol_sha256"], "deployment protocol changed")
        check([r["t"] for r in replay["rows"]] == [0, 4, 52], "deployment replay set")
        for r in replay["rows"]:
            matches(r, dict(episode=1201007, valid=True, exact_singleton=True,
                            noise=noise_digest(TASK, 1201007, r["t"])), "deployment verification")
            check(sha(r["target"]) and 0 <= r["arm_max_mrad"] <= 5 and 0 <= r["grip_max"] <= .05, "deployment tolerance")
        result.update(deploy_receipt_sha256=digest(path), inference_git=replay["revision"],
                      arm_max_mrad=max(r["arm_max_mrad"] for r in replay["rows"]),
                      grip_max=max(r["grip_max"] for r in replay["rows"]))
    return result


def sampling(mode, t):
    touch = [max(0, i) for i in range(t - 31, t + 1)]
    past = short_indices(t) if mode.endswith("_SHORT") else long_indices(t)
    current = mode in CURRENT
    return dict(history_source_indices=[t]*4 if current else past, rgb_indices=[t]*17 if current else past+[t],
                touch_indices=touch, current_indices=[t]*4, length=min(t, 31), uses_touch=parent(mode) != "V")


def packet_rows(packets, z, plans, identity, n):
    mode, scene = identity["mode"], identity["scene"]
    check(len(packets) == (n+3)//4 and np.array_equal(plans["t"], np.arange(0, n, 4))
          and np.array_equal(plans["target"], z["predicted_chunks"]), "incomplete native predictions")
    g = plans["gates"]
    check(g.shape == (len(packets), 20, 16, 3) and plans["noise"].shape == (len(packets), 16, 8),
          "bad request arrays")
    for j, used in enumerate((parent(mode) == "D", parent(mode) == "NF", True)):
        check(np.all((g[..., j] >= 0) & (g[..., j] <= 1)) if used else np.all(g[..., j] == -1),
              "gate routing mismatch")
    for i, r in enumerate(packets):
        t = i * 4
        expected = sampling(mode, t)
        noise = noise_digest(TASK, scene, t)
        check(array_sha(plans["noise"][i]) == noise, "unpaired recorded noise")
        matches(r, dict(**identity, **expected, executed=min(n-t, 4), t=t, time_s=t*.05, noise_sha256=noise,
                        prediction_sha256=array_sha(plans["target"][i]), gates_sha256=array_sha(g[i])),
                "request clock or packet identity")
        validate_variant(r, mode, require=True)
        check(all(sha(v) for v in r["input_sha256"].values()) and
              r["input_sha256"]["state"] == array_sha(z["joints"][t]) and
              r["input_sha256"]["length"] == array_sha(np.int64(min(t, 31))), "packet input mismatch")
        if mode in NEW:
            matches(r, dict(wire_rgb_indices=expected["rgb_indices"],
                            wire_touch_indices=expected["touch_indices"] if expected["uses_touch"] else [],
                            noise_key=[0, "recog/07", scene, t, "sample"]), "wire indices")
        if mode in CURRENT:
            check(r["wire_rgb_indices"] == [t], "Current wire must carry only current RGB")
        clocks = {k: r.get(k) for k in ("latency_ms", "roundtrip_ms", "pack_ms", "client_ms")}
        for name, value in clocks.items():
            if value is None and name in ("pack_ms", "client_ms") and mode in OLD:
                continue
            check(value is not None and 0 <= value == plans[name][i] and np.isfinite(value), "request clock")
        yield dict(**ident(key(identity)), t=t, executed=r["executed"], **clocks)


def episode(root, trained, scene):
    from adaptive_tac_archive import official
    from recog07_freeze_report_trace import arrays, trace_checks

    mode, seed = trained["mode"], trained["seed"]
    k = mode, seed, scene
    rel = Path(TASK) / f"{mode}_s{seed}" / str(scene)
    folder = root / "rollout" / rel
    score_path = root / "media" / rel / "score.json"
    receipt_path = folder / "completed.json"
    done = read_json(receipt_path)
    check(not (folder / "failed.json").exists() and trained["inference_git"], "unresolved receipt or deployment")
    identity = dict(task=TASK, mode=mode, seed=seed, scene=scene, checkpoint_sha256=trained["checkpoint_sha256"],
                    revision=trained["inference_git"])
    matches(done, dict(**identity, group=queue(scene), consumed=True, official_valid=True, archive_complete=True,
                       gaps=[], gate_order=["gf", "gq", "gh"], split_sha256=trained["split_sha256"]), "terminal")
    validate_variant(done, mode, require=True)
    if mode in NEW:
        matches(done, dict(train_hash=trained["config_hash"], train_revision=trained["git"],
                           protocol_sha256=trained["protocol_sha256"], cache_sha256=trained["cache_sha256"]),
                "training and rollout")
    hashes = done["sha256"]
    report, tr, goals, packets = (verified(folder / name, hashes[name]) for name in
                                  ("results.json", "trace.json", "goals.json", "requests.json"))
    row = official(report, done)
    n = row["steps"]
    matches(done, dict(steps=n, frames=n+1, requests=(n+3)//4, success=row["success"], reason=row["reason"]),
            "official outcome")
    score, receipt_sha = read_json(score_path), digest(receipt_path)
    matches(score, dict(official_valid=True, receipt_sha256=receipt_sha, native_sha256=hashes["results.json"],
                        reset=tr["reset"], initial=tr["initial"], geometry=done["geometry"]), "score")
    matches(score["episode"], dict(**identity, group=queue(scene), steps=n, success=row["success"],
                                   reason=row["reason"]), "scored episode")
    validate_variant(score["episode"], mode, require=True)
    if mode in NEW:
        check(score["pixels_verified"] is True, "full native score required")
        matches(score["episode"], {k: done[k] for k in ("run_id", "config_hash", "cache_sha256",
                "train_hash", "train_revision", "split_sha256", "protocol_sha256")}, "score provenance")
    matches(score["checks"], dict(verified_input_packets=len(packets), frames=n+1, decoded_per_stream=n+1),
            "sensor verification")
    matches(tr, dict(**identity, goal=row["goal_status"], score=report["success_contract"], dt=.05,
                     physics_dt=.01, decimation=5, steps=n, destination="bowl", quaternion="wxyz"), "trajectory")
    check(done["geometry"]["matches"] and score["first"]["noise_sha256"] == packets[0]["noise_sha256"]
          and score["first"]["input"] == packets[0]["input_sha256"], "first observation")
    for filename in ("trajectory.npz", "plans.npz", "frames.json"):
        check(digest(folder / filename) == hashes[filename], f"changed {filename}")
    z = arrays(folder / "trajectory.npz", n)
    trace_checks(z, tr, goals)
    with np.load(folder / "plans.npz", allow_pickle=False) as file:
        check(len(set(file.files)) == len(file.files), "duplicate plan array")
        clocks = list(packet_rows(packets, z, dict(file), identity, n))
    issued = {r["t"]: (dict(r, rgb_indices=r["current_indices"]) if mode in CURRENT else r) for r in packets}
    stats, contacts = stages(z, goals, issued, score, parent(mode))
    check(stats["correct_lift"] == int(stats["target_lift_i"] is not None)
          and stats["placement"] == (int(row["success"]) if stats["correct_lift"] else None)
          and bool(stats["stable_i"]) == row["success"], "inconsistent lift or placement")
    counts = {}
    for metric in CATEGORIES:
        values = Counter(c[metric] for c in contacts)
        check(set(values) <= {0, 1, -1, None}, "bad event status")
        for suffix, count in zip(("num", "den", "unknown", "ineligible"),
                                 (values[1], values[0]+values[1], values[-1], values[None]), strict=True):
            check(count == stats[f"{metric}_{suffix}"], f"event count {metric}")
            counts[f"{metric}_{suffix}"] = count
    label = "success" if row["success"] else next((name for attr, name in
             (("target_lift_i", "no_correct_lift"), ("geometry_i", "no_geometry"), ("released_i", "no_release"))
             if stats[attr] is None), "not_stable")
    video = score["video"]
    check(video["decoded_frames"] == n+1 and video["fps"] == 20 and video["pts_checked"]
          and sha(video["sha256"]), "unverified native video")
    e = dict(**ident(k), **variant(mode), source=origin(mode),
             status="valid_success" if row["success"] else "valid_timeout" if row["truncated"] or n == 552
             else "valid_failure", success=int(row["success"]), steps=n, reason=row["reason"], stage=label,
             requests=len(packets), target_slot=tr["layout"]["target_slot"], attempt=done["dispatched"]["attempt"],
             **{name: stats[name] for name in STAGE_FIELDS}, **counts,
             checkpoint_sha256=trained["checkpoint_sha256"], revision=done["revision"], receipt_sha256=receipt_sha,
             score_sha256=digest(score_path), scorer_sha256=score["source_sha256"], video_sha256=video["sha256"],
             rollout_config_sha256=done["dispatched"]["config_hash"], **poses(tr),
             first_rgb_sha256=packets[0]["input_sha256"]["rgb"], first_noise_sha256=packets[0]["noise_sha256"],
             **{f"{name.split('.')[0]}_sha256": hashes[name] for name in
                ("trajectory.npz", "plans.npz", "goals.json", "results.json", "requests.json", "frames.json")})
    events = [dict(**ident(k), **{field: c[field] for field in CONTACT_FIELDS}) for c in contacts]
    return e, events, clocks


def verify_old(results, models, episodes):
    frozen = unique((r for r in rows(results / PAPER / "tables/per_episode.csv")
                     if r["task"] == TASK and r["mode"] in OLD), key)
    trained = unique((r for r in rows(results / ADAPTIVE / "data/models.csv")
                      if r["task"] == TASK and r["mode"] in OLD), lambda r: (r["mode"], int(r["seed"])))
    for m in models:
        if m["mode"] in OLD:
            ref = trained[m["mode"], m["seed"]]
            check(all(str(m[field]) == ref[field] for field in m.keys() & ref.keys()), "old training mismatch")
    old = [e for e in episodes if e["mode"] in OLD]
    check(len(old) == len(frozen) == 180, "incomplete baseline")
    for e in old:
        ref = frozen[key(e)]
        for field in e.keys() & ref.keys() - {"source", "requests"}:
            value = "N/A" if e[field] is None else str(e[field])
            check(value == ref[field], f"{key(e)} differs from paper_nf at {field}: {value}/{ref[field]}")


def current_index(path, expected):
    """Require an explicitly pinned, completed two-mode export before reading Current."""
    check(path and sha(expected) and digest(path) == expected, "missing or changed Table 3 seal")
    index = unique((r for r in rows(path) if r["mode"] in CURRENT), key)
    check(set(index) == {(m, s, c) for m in CURRENT for s in SEEDS for c in SCENES}
          and all(sha(r["receipt_sha256"]) and sha(r["score_sha256"]) and r["success"] in ("0", "1")
                  and r["correct_lift"] in ("0", "1") for r in index.values()), "unsealed Current rows")
    return index


def collect(out, adaptive_run, results=RESULTS, new_run=None, current_run=None, current_csv=None,
            current_sha256=None, current_release=None, deploy_root=None):
    inputs = [(adaptive_run, OLD)]
    check(not deploy_root or (new_run and deploy_root.is_dir()), "ST deployment directory requires --new-run")
    if new_run:
        inputs.append((new_run, NEW))
    current = {}
    if current_release:
        check(current_run and not current_csv and current_sha256, "provide Current run and approved release hash")
    elif current_run or current_csv or current_sha256:
        check(current_run is not None, "Table 3 native records required")
        current = current_index(current_csv, current_sha256)
        inputs.append((current_run, CURRENT))
    models, episodes, events, requests = [], [], [], []
    for root, modes in inputs:
        for mode in modes:
            for seed in SEEDS:
                sub = Path(TASK) / f"{mode}_s{seed}"
                if not (root / "train" / sub / "completed.json").exists():
                    check(mode in NEW and not any((root / "rollout" / sub).glob("*/completed.json")),
                          f"no training endpoint for {mode} s{seed}")
                    continue
                trained = model(root, mode, seed, deploy_root if mode in NEW else None)
                models.append(trained)
                for scene in SCENES:
                    if mode in NEW and not (root / "media" / sub / str(scene) / "score.json").exists():
                        continue
                    e, contacts, clocks = episode(root, trained, scene)
                    if mode in CURRENT:
                        ref = current[key(e)]
                        check(all(str(e[f]) == ref[f] for f in ("checkpoint_sha256", "receipt_sha256",
                              "score_sha256", "correct_lift", "success", "steps", *POSE_FIELDS)),
                              f"sealed Current mismatch {key(e)}")
                    episodes.append(e)
                    events.extend(contacts)
                    requests.extend(clocks)
                print(f"{mode} s{seed} checked, cumulative {len(episodes)} episodes", flush=True)
    if current_release:
        trained = {(m, s): model(current_run, m, s) for m in CURRENT for s in SEEDS}
        episodes.extend(verified_rows(current_release, current_sha256, trained))
        models.extend(trained.values())
    verify_old(results, models, episodes)
    write(out / "models.csv", models)
    write(out / "per_episode.csv", episodes)
    write(out / "contacts.csv", events)
    write(out / "clocks.csv.gz", requests)
    write_json(out / "source.json", dict(plan_sha256=digest(PLAN), current_sha256=current_sha256,
                                         models=len(models), episodes=len(episodes), requests=len(requests),
                                         contacts=len(events), noise="recog/07 draw 0, CPU verified per request"))
    seal(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "adaptive-run", "new-run", "deploy-root", "current-run", "current-csv", "current-release"):
        p.add_argument("--" + name, type=Path, required=name in ("out", "adaptive-run"))
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--current-sha256")
    args = p.parse_args()
    new_output(args.out)
    collect(**vars(args))
