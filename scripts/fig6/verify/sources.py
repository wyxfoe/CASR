"""Reconcile the frozen selection against both releases and the original records.

This audit is separate from packet preparation and replay. Torch is used only for
the CPU PRNG of the existing draw. There is no policy import or model invocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import (ADAPTIVE, DEPLOY, PAPER, SNAPSHOT, TIMES, arrays, by_key, check, checksum_list,
                     cpu_only, digest, fingerprint, load, output_csv, output_json, reference, rows,
                     safe_child, seal)

PINNED = {
    "public": "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b",
    "live": "f2f7b43eb03b94b23d7be3548b18569bbae12633636f72e653072c3a334ad85a",
    "paper": "0c2b6459c6cd1e5d7f65826c76670853ee5f048d2f13dd8fc5baff3c92520c74",
    "timeline": "fc939e2aea7d9158026aac1fa11d9a0a434cb2fccaeb1b79c2569a1091a9a9e4",
    "increment": "63c3a28fceeee6cd30585b85e7c9100723da7c8df42f23acd9d116a99d032afd",
    "prior_weights": "6ff7f71002c265cf69767dce9dd82f178ccf9cfcc7518b9c72b800a50c446659",
}
CAMERAS = ("agentview", "wristview")
FINGERS = ("gsmini_left", "gsmini_right")
CAPS = ["cap_smooth", "cap_horizontal", "cap_crosshatch"]


def verify_tree(folder, key):
    entries = checksum_list(folder / "SHA256SUMS", PINNED[key])
    for name, value in entries.items():
        check(digest(safe_child(folder, name)) == value, f"{key} checksum failure: {name}")
    return len(entries)


def match(record, **fields):
    for key, value in fields.items():
        check(record[key] == value, f"mismatch for {key} (expected {value})")


def verify_package(control, item, upstream):
    folder = control / "packages" / item["revision"]
    entries = checksum_list(folder / "source.sha256", item["package_sha256"])
    for name, value in entries.items():
        origin = upstream if name.startswith("roboverse_learn/") else folder
        check(digest(safe_child(origin, name)) == value, f"source drift in {name}")
    return entries


def training(run, data, tables, source, prior, weights):
    models, releases, signed, schedule = (
        by_key(rows(path), "task", "mode", seed) for path, seed in [
            (data / "models.csv", "seed"), (data / "deployment.csv", "seed"),
            (tables / "checkpoint_manifest.csv", "seed"), (data / "train_plan.csv", "train_seed")])
    verified = []
    for (mode, seed), weight in weights.items():
        key = ("recog07", mode, seed)
        m, release, manifest, plan = (d[key] for d in (models, releases, signed, schedule))
        check(weight.items() <= manifest.items() and m["storage_prefix"] == f"train/recog07/{mode}_s{seed}"
              and manifest["verified"] == "h200_weight+train+routes", "weight index")
        ckpt = weight["checkpoint_sha256"]
        rec = weight["training_receipt_sha256"]
        config = weight["config_hash"]
        match(m, updates="8000", batch="128", checkpoint_sha256=ckpt, receipt_sha256=rec,
              config_hash=config, split_sha256=weight["split_sha256"], git=source["train"]["revision"])
        match(plan, steps="8000", batch="128", config_hash=config, run_id=ADAPTIVE)
        match(release, status="valid", revision=DEPLOY, device="NVIDIA H200")
        parent = run / m["storage_prefix"]
        completed = load(parent / "completed.json")
        contract = load(parent / "manifest.json")
        dep = run / "control" / f"deploy_recog07_{mode}_s{seed}.json"
        cache = run / "cache/recog07/complete.json"
        check(digest(parent / "completed.json") == rec and digest(dep) == release["sha256"]
              and digest(cache) == m["cache_sha256"] and load(cache)["sensor_sha256"] == weight["sensor_sha256"]
              and prior[f"recog07/{mode}_s{seed}/model.pt"] == ckpt, "receipt or prior digest")
        identity = dict(task="recog07", mode=mode, seed=int(seed))
        for item in (contract, completed):
            match(item, **identity, config_hash=config, steps=8000, git=m["git"],
                  cache_sha256=m["cache_sha256"], split_sha256=m["split_sha256"],
                  stats_sha256={k: m["stats_" + k] for k in ("cm", "cs", "ym", "ys")})
        match(completed, optimizer_steps=8000)
        match(contract, architecture="adaptive_v1", run_id=ADAPTIVE, batch=128, cond_dim=9, site="block1",
              sensor_sha256=weight["sensor_sha256"], source_manifest=source["train"]["package_sha256"],
              torch="2.7.0+cu126", horizon=16, midpoint=10,
              protocol_sha256=digest(run / "control/protocol.json"))
        match(load(dep), **identity, valid=True, checkpoint_sha256=ckpt, revision=DEPLOY,
              device="NVIDIA H200", train_revision=m["git"], bank_sha256=m["cache_sha256"])
        check(completed["sha256"]["model.pt"] == ckpt, "training receipt checksum")
        for path, value in completed["sha256"].items():
            if path not in {"resume.pt", "model.pt"}:
                check(digest(safe_child(parent, path)) == value, f"training artifact {path}")
        present = (parent / "model.pt").is_file()
        if present:
            check(digest(parent / "model.pt") == ckpt, "checkpoint file mismatch")
        verified.append(dict(mode=mode, train_seed=seed, checkpoint_sha256=ckpt, config_hash=config,
                             train_receipt_sha256=rec, deploy_sha256=release["sha256"],
                             sensor_sha256=weight["sensor_sha256"], prior_H200_file_hash_matches=1,
                             training_and_deployment_match=1, local_weight_bytes_checked=int(present)))
    return verified


def physical_clock(trajectory, event, expected):
    # Row zero is the initialized state. Every following row stores five ticks.
    force = trajectory["gel_force_w"][1:].reshape(-1, 2, 3, 3)
    check(np.isfinite(force).all(), "invalid force")
    load_by_object = np.any(force != 0, axis=(1, 3))
    sustained = np.logical_and.reduce([load_by_object[i:i+len(force)-4] for i in range(5)])
    start, object_index = np.argwhere(sustained)[0]
    onset = int(start) + 1
    check(onset == int(expected) and CAPS[object_index] == "cap_crosshatch", "first sustained contact")
    match(event, first_touch_tick=onset, cap=CAPS[object_index], confirm_tick=onset + 4,
          image_status="matched", ambiguous=False)
    side = ("left", "right").index(event["touch_side"])
    active_ticks = np.flatnonzero(force[start:event["last_tick"], side, object_index].any(axis=1)) + onset
    pad = event["touch_frame"]
    check(np.min(abs((active_ticks + 4) // 5 - pad)) <= 1 and event["touch_confirm_frame"] == pad + 1,
          "pad/force timing disagreement")
    first = max(pad + 1, (event["confirm_tick"] + 4) // 5)
    read = 4 * ((first + 3) // 4)
    check(read == event["read_request_t"] == 52 and 48 * 5 < onset <= 52 * 5, "contact/read boundary")
    return dict(tick100=onset, confirmed_tick100=onset + 4, first_pad=pad, pad_confirm=pad + 1,
                pad_side=event["touch_side"], first_read=read)


def verify_noise(scene, t, value):
    import torch
    encoded = json.dumps((0, "recog/07", scene, t, "sample")).encode()
    seed = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    check(np.array_equal(value, torch.randn(16, 8, generator=gen, device="cpu", dtype=torch.float32).numpy()),
          "stored noise does not match native draw 0")
    return seed


def verify_request(t, record, frozen, timeline, plans, trajectory, views, identity):
    history = list(range(t - 31, t, 2))
    mode = identity["mode"]
    match(record, **identity, t=t, time_s=t * .05, length=31, executed=4, rgb_indices=history + [t],
          touch_indices=list(range(t - 31, t + 1)), history_source_indices=history,
          current_indices=[t] * 4, uses_touch=(mode == "NF"))
    common = dict(scene=str(identity["scene"]), train_seed=str(identity["seed"]), source_mode=mode,
                  executed="4", length="31", mask="1", current_agent="0", current_wrist="0", position="history_only")
    match(frozen, **common, request_t=str(t), reference_t="27", noise_id="0",
          stage={48: "pre_contact", 52: "first_readable", 56: "post_contact"}[t],
          early_indices="|".join(map(str, history[:8])), late_indices="|".join(map(str, history[8:])))
    common["seed"] = common.pop("train_seed")
    common["mode"] = common.pop("source_mode")
    match(timeline, **common, t=str(t), key=frozen["archive_key"], queue=frozen["queue"],
          visible_past=frozen["visible_past"], uses_touch=str(int(mode == "NF")),
          history_source_indices="|".join(map(str, history)))
    visible = [i for i in history if 1 in views[i]]
    check(views[t] == (0, 0) and 27 in visible and visible == list(map(int, frozen["visible_past"].split("|"))),
          "visibility disagreement")
    i, = np.flatnonzero(plans["t"] == t)
    hashes = record["input_sha256"]
    # The recorder hashes the packed observation before the wire drops V touch.
    check(set(hashes) == {"state", "rgb", "length", "touch"}
          and hashes["length"] == fingerprint(np.int64(31))
          and hashes["state"] == fingerprint(trajectory["joints"][t]), "input provenance")
    for field, name in (("noise", "noise"), ("target", "prediction"), ("gates", "gates")):
        a = plans[field][i]
        check(a.dtype == np.float32 and np.isfinite(a).all() and fingerprint(a) == record[name + "_sha256"],
              f"archived {field} mismatch")
    check(np.array_equal(plans["target"][i], trajectory["predicted_chunks"][i])
          and np.array_equal(trajectory["raw_targets"][t:t + 4], plans["target"][i, :4]), "executed prefix")
    gates = plans["gates"][i]
    active = 1 if mode == "NF" else 2
    check(gates.shape == (20, 16, 3) and (gates[..., :active] == -1).all()
          and ((gates[..., active:] >= 0) & (gates[..., active:] <= 1)).all(), "gate fields")
    seed = verify_noise(identity["scene"], t, plans["noise"][i])
    xyz = trajectory["objects"][:, 1, :3].astype(float)
    xyz_tcp = trajectory["ee"][:, :3].astype(float)
    delta = (trajectory["joints"][t] - trajectory["joints"][48]).astype(float)
    return dict(archive_key=frozen["archive_key"], t=t, source_mode=mode, train_seed=identity["seed"],
                scene=identity["scene"], visible_past=frozen["visible_past"],
                t27_agent=views[27][0], t27_wrist=views[27][1], seed_draw0=seed,
                state_sha256=hashes["state"], length_sha256=hashes["length"], rgb_sha256=hashes["rgb"],
                touch_sha256=hashes.get("touch", ""), noise_sha256=record["noise_sha256"],
                gates_sha256=record["gates_sha256"], prediction_sha256=record["prediction_sha256"],
                gh_first4=gates[:, :4, 2].mean(dtype=float),
                gq_first4=gates[:, :4, 1].mean(dtype=float) if mode == "NF" else "",
                arm_L2_from48_mrad=np.linalg.norm(delta[:7]) * 1000,
                ee_from48_mm=1000 * np.linalg.norm(xyz_tcp[t] - xyz_tcp[48]),
                cap_max_from27_early_mm=1000 * np.linalg.norm(xyz[history[:8]] - xyz[27], axis=1).max(),
                ee_span_from27_early_mm=1000 * np.linalg.norm(xyz_tcp[history[:8]] - xyz_tcp[27], axis=1).max())


def collect(args):
    cpu_only()
    tracks, requests, jobs, weights = reference(args.reference)
    run = args.runs / ADAPTIVE
    live = run / "control/live_final"
    public = args.results / ADAPTIVE
    data = public / "data"
    paper = args.results / PAPER
    tables = paper / "tables"
    history = paper / "timeline/history"
    inc = paper / "timeline/increment"
    verified = {k: verify_tree(p, k) for k, p in {
        "public": public, "paper": tables, "live": live, "timeline": history, "increment": inc}.items()}
    snapshot = load(live / "snapshot.json")
    check(snapshot == load(public / "checks/snapshot.json") and
          digest(live / "ledger.jsonl") == snapshot["sha256"], "snapshot drift")
    sources = load(data / "sources.json")
    check(sources["deploy"]["revision"] == DEPLOY, "deployment revision")
    packages = {k: verify_package(run / "control", sources[k], args.upstream) for k in ("train", "deploy", "sim2")}
    for file in ("train_plan.csv", "rollout_plan.csv", "protocol.json", "scenes.json"):
        check(digest(data / file) == digest(run / "control" / file), f"schedule drift {file}")
    prior = checksum_list(args.runs / PAPER / "M/adaptive_remote.sha256", PINNED["prior_weights"])
    model_rows = training(run, data, tables, sources, prior, weights)
    episodes = by_key(rows(data / "episodes.csv"), "task", "mode", "seed", "scene")
    schedule = by_key(rows(data / "rollout_plan.csv"), "task", "mode", "train_seed", "scene_id")
    archive = by_key(rows(data / "archive_index.csv"), "key")
    paper_rows = by_key((r for r in rows(tables / "per_episode.csv") if r["protocol_id"] == ADAPTIVE), "book")
    events = by_key(rows(history / "history_events.csv"), "key")
    history_rows = by_key((r for r in rows(history / "history_requests.csv.gz") if
                           (r["key"], r["t"]) in requests), "key", "t")
    extras = by_key(rows(inc / "no_choice_views.csv.gz"), "key", "frame")
    request_rows, track_rows = [], []
    for track in tracks:
        key = track["archive_key"]
        scene, seed, mode = (track[k] for k in ("scene", "train_seed", "source_mode"))
        ident = ("recog07", mode, seed, scene)
        episode, job, idx, old = episodes[ident], schedule[ident], archive[key,], paper_rows[key,]
        checkpoint = weights[mode, seed]["checkpoint_sha256"]
        match(track, revision=DEPLOY, source_checkpoint_sha256=checkpoint, noise_id="0")
        match(job, run_id=ADAPTIVE, config_hash=episode["config_hash"], train_hash=weights[mode, seed]["config_hash"])
        csv_fields = dict(task="recog07", mode=mode, seed=seed, scene=scene, checkpoint_sha256=checkpoint,
                          receipt_sha256=track["receipt_sha256"])
        match(idx, **csv_fields, store="h20", group=track["queue"], member_count="16")
        for r in (episode, old):
            match(r, **csv_fields, config_hash=job["config_hash"], revision=DEPLOY, first_probe="cap_crosshatch",
                  first_probe_target="0", queue=track["queue"], first_touch_tick=track["first_touch_tick"],
                  first_read_request_t="52", target_slot=track["target_slot"],
                  trajectory_sha256=track["trajectory_sha256"], score_sha256=idx["score_sha256"])
        match(old, noise_id="0", model_version="adaptive_v1", scene_seed=scene)
        identity = dict(task="recog07", mode=mode, seed=int(seed), scene=int(scene), revision=DEPLOY,
                        checkpoint_sha256=checkpoint)
        folder = safe_child(run, idx["native"])
        completed = load(folder / "completed.json")
        receipt = load(live / "receipts" / f"{key}.json")
        match(load(live / "grants" / f"{key}_1.json"), **identity, config_hash=job["config_hash"], run_id=ADAPTIVE)
        check(receipt["ok"] and {k: v for k, v in receipt.items() if k not in ("ok", "out")} == completed
              and digest(folder / "completed.json") == idx["receipt_sha256"], "completion mismatch")
        match(completed, **identity, archive_complete=True, official_valid=True, gate_order=["gf", "gq", "gh"],
              train_seed=int(seed), consumed=True, scene_seed=int(scene), frames=int(idx["steps"]) + 1)
        for name, value in completed["code_sha256"].items():
            check(packages["sim2"][f"scripts/{name}.py"] == value, "recorder version")
        for name, value in completed["sha256"].items():
            path = safe_child(folder, name)
            if not name.startswith("raw/") or path.exists():
                check(digest(path) == value, f"{key} member hash {name}")
        check(completed["sha256"]["trajectory.npz"] == track["trajectory_sha256"]
              and len(completed["sha256"]) == 15 and not completed["gaps"], "trajectory identity")
        match(load(live / "media" / f"{key}.json"), name=key, archive=idx["archive"], storage="h20",
              archive_sha256=idx["archive_sha256"], bytes=int(idx["bytes"]), receipt_sha256=idx["receipt_sha256"])
        match(load(run / "control/vault_check" / f"{key}.json"), archive=idx["archive"],
              sha256=idx["archive_sha256"], bytes=int(idx["bytes"]))
        score_path = safe_child(run, idx["score"])
        check(digest(score_path) == idx["score_sha256"], "score identity")
        score = load(score_path)
        match(score, native_sha256=completed["sha256"]["results.json"], receipt_sha256=idx["receipt_sha256"])
        trace = load(folder / "trace.json")
        match(trace, **identity, physics_dt=.01, dt=.05, decimation=5, object_names=CAPS)
        trajectory = arrays(folder / "trajectory.npz")
        plans = arrays(folder / "plans.npz")
        clock = physical_clock(trajectory, score["events"][0], track["first_touch_tick"])
        match(events[key,], first_pad=str(clock["first_pad"]), first_pad_confirm=str(clock["pad_confirm"]),
              first_read_request="52", policy_read="52" if mode == "NF" else "", target_object="cap_horizontal",
              first_probe="cap_crosshatch", first_touch_tick=str(clock["tick100"]))
        frame_index = load(folder / "frames.json")
        check(len(frame_index) == completed["frames"], "frame count")
        for i, fr in enumerate(frame_index):
            match(fr, t=i, time_s=i * .05, sim_step=trace["first_counter"] + i, scene_seed=int(scene),
                  request_t=i // 4 * 4 if i < completed["steps"] else None)
            check(set(fr["sha256"]) == set(CAMERAS + FINGERS), "camera identity")
        packets = by_key(load(folder / "requests.json"), "t")
        views = {}
        for i in range(17, 57):
            if score["visibility"]["status"] == "measured":
                ev = score["visibility"]["evidence"].get(str(i))
                if ev:
                    views[i] = tuple(ev[c]["visible"] for c in CAMERAS)
            elif (key, str(i)) in extras:
                ev = extras[key, str(i)]
                views[i] = int(ev["agent"]), int(ev["wrist"])
        for t in TIMES:
            request_rows.append(verify_request(t, packets[t,], requests[key, str(t)],
                                               history_rows[key, str(t)], plans, trajectory, views, identity))
        track_rows.append(dict(archive_key=key, source_mode=mode, train_seed=seed, scene=scene, **clock,
                               t27_agent=views[27][0], t27_wrist=views[27][1], archive_sha256=idx["archive_sha256"],
                               archive_bytes=idx["bytes"], score_sha256=idx["score_sha256"],
                               config_hash=job["config_hash"], train_config_hash=job["train_hash"],
                               plans_sha256=completed["sha256"]["plans.npz"],
                               frames_sha256=completed["sha256"]["frames.json"],
                               requests_sha256=completed["sha256"]["requests.json"]))
    summary = dict(snapshot=SNAPSHOT, deployment=DEPLOY, collector=sources["sim2"]["revision"],
                   verified_manifests=verified, verified_sources={k: len(d) for k, d in packages.items()},
                   trajectories=len(track_rows), requests=len(request_rows), scheduled_keys=len(jobs),
                   training_and_prior_weight_receipts=len(model_rows),
                   original_checkpoint_files_checked_here=sum(row["local_weight_bytes_checked"] for row in model_rows),
                   raw_assets_assessed_separately=True, model_calls=0)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, records in (("source_clocks", track_rows), ("source_requests", request_rows),
                          ("source_models", model_rows)):
        output_csv(args.out / f"{name}.csv", records)
    output_json(args.out / "summary.json", summary)
    seal(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "results", "runs", "upstream", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    collect(parser.parse_args())
