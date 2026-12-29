"""Cross-index two independent exports of the same sealed development runs."""

import csv
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

from .identity import (ADAPTIVE, BASE, LEGACY, OLD, PAPER, PARAMS, ROUTES, SCENES,
                       SEEDS, TASK, canonical, check, digest, index, require, sha)

RESULTS = Path(__file__).resolve().parents[3] / "docs/results"
MODELS = tuple(product(OLD, SEEDS))
EPISODES = tuple(product(OLD, SEEDS, SCENES))
MODEL_FIELDS = ("mode", "seed")
EPISODE_FIELDS = (*MODEL_FIELDS, "scene")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def records(path, fields=MODEL_FIELDS, keys=MODELS):
    return index((r for r in read_csv(path) if r["task"] == TASK and r["mode"] in OLD),
                 fields, keys)


def signed_sources(results):
    # Verify the files even when offline, without access to the original Git objects.
    inputs = {}
    for line in Path(__file__).with_name("inputs.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        require(sha((results / name).read_bytes()) == expected, f"sealed input changed: {name}")
        inputs[name] = expected
    data = results / ADAPTIVE / "data"
    frozen = json.loads((data / "frozen.json").read_bytes())
    for name, expected in frozen.items():
        require(sha((data / name).read_bytes()) == expected, f"adaptive input changed: {name}")
    snapshot = json.loads((data.parent / "checks/snapshot.json").read_bytes())
    check(snapshot["counts"], grants=660, receipts=660, media=660)
    protocol = json.loads((data / "protocol.json").read_bytes())
    check(protocol, run_id=ADAPTIVE, architecture="adaptive_v1", checkpoint="last",
          steps=8000, batch=128, seeds=[0, 1, 2], horizon=16, midpoint_steps=10,
          past_offsets=list(range(-31, 0, 2)), present_offsets=[0] * 4)
    require(set(protocol["task_modes"][TASK]) == LEGACY.keys(), "unreviewed Adaptive mode")
    return inputs, frozen, json.loads((data / "sources.json").read_bytes())


def plans(data):
    def selected(file):
        return (r for r in read_csv(data / file) if r["task"] == TASK)

    train = index(selected("train_plan.csv"), ("mode", "train_seed"), product(LEGACY, SEEDS))
    rollout = index(selected("rollout_plan.csv"), ("mode", "train_seed", "scene_id"),
                    product(LEGACY, SEEDS, SCENES))
    for (mode, seed, scene), job in rollout.items():
        check(job, train_hash=train[mode, seed]["config_hash"], attempt="1",
              queue=SCENES[scene], run_id=ADAPTIVE)
    return train, rollout


def model_rows(data, tables, plan, sources, frozen, split):
    paper = records(tables / "checkpoint_manifest.csv")
    original = records(data / "models.csv")
    trained = records(data / "training.csv")
    deployed = records(data / "deployment.csv")
    routes = records(data / "pathway_check.csv", ("mode",), product(OLD))
    out = {}
    for key in MODELS:
        mode, seed = key
        p, m, t, deploy = paper[key], original[key], trained[key], deployed[key]
        prefix = f"train/{TASK}/{mode}_s{seed}"
        params = str(PARAMS[mode])
        paths = "gh" if mode == "V" else "gh gq u z"
        check(routes[mode,], routes=paths, total=params, trainable=params,
              connected_after_isolated_test=params, active_after_isolated_test=params)
        check(plan[key], config_hash=p["config_hash"], steps="8000", batch="128", attempt="1")
        check(p, git=sources["train"]["revision"], inference_version=sources["deploy"]["revision"],
              version="adaptive_v1", steps="8000", batch="128", params=params, pathways=paths,
              source=f"{ADAPTIVE}/{prefix}/model.pt", training_receipt_sha256=m["receipt_sha256"],
              encoder="V-JEPA2" if mode == "V" else "V-JEPA2+TemporalAE", noise="0",
              input_dim="9", label="A[t]", sensor_sha256=split["sensor_sha256"],
              split_sha256=split["split_sha256"])
        shared = {k: p[k] for k in ("git", "checkpoint_sha256", "split_sha256", "config_hash", "params")}
        check(m, **shared, updates="8000", batch="128", trainable=params, storage_prefix=prefix,
              connected_numel=params, active_tensor_numel=params, cache_sha256=split["index_sha256"])
        check(t, **shared, train="20933", val="2318", steps="8000", n_active_8000=params,
              trainable=params, cache_sha256=m["cache_sha256"], sensor_sha256=p["sensor_sha256"],
              receipt_sha256=m["receipt_sha256"], windows="1024000", deployment_receipt="True")
        check(deploy, status="valid", revision=p["inference_version"])
        require(float(deploy["max_arm_mrad"]) <= 5 and float(deploy["max_gripper"]) <= .05,
                "outside historical deployment tolerance")
        stats = {k: m["stats_" + k] for k in ("cm", "cs", "ym", "ys")}
        streams = {k: m[k + "_digest"] for k in ("order", "noise", "tau")}
        require(stats == json.loads(p["norm"]) == json.loads(t["stats_sha256"]), "normalization")
        require(streams == json.loads(t["streams"]), "sampling streams")
        out[key] = dict(task=TASK, variant=canonical(LEGACY[mode]), seed=seed, parent=mode,
                        model_version=p["version"], pathways=paths, params=params, updates=m["updates"],
                        batch=m["batch"], train_revision=p["git"], inference_revision=p["inference_version"],
                        protocol_sha256=frozen["protocol.json"], config_hash=p["config_hash"],
                        cache_sha256=m["cache_sha256"], split_sha256=m["split_sha256"],
                        sensor_sha256=p["sensor_sha256"], normalization_sha256=digest(stats),
                        **{"stats_" + k: v for k, v in stats.items()}, init_sha256=t["init_sha256"],
                        **{k + "_digest": v for k, v in streams.items()}, order_sha256=m["order_sha256"],
                        source_digest=t["source_digest"], receipt_sha256=m["receipt_sha256"],
                        deployment_sha256=deploy["sha256"], checkpoint_sha256=p["checkpoint_sha256"],
                        resume_recorded_sha256=m["optimizer_sha256"], source=p["source"])
    require(len({m["checkpoint_sha256"] for m in out.values()}) == 6, "checkpoint reused across keys")
    require(len({m["normalization_sha256"] for m in out.values()}) == 1, "normalization drift")
    for seed in SEEDS:
        for field in ("order_digest", "noise_digest", "tau_digest"):
            require(out["V", seed][field] == out["NF", seed][field], f"unpaired {field}")
    return out


def episode_rows(data, tables, plan, models):
    paper = records(tables / "per_episode.csv", EPISODE_FIELDS, EPISODES)
    original = records(data / "episodes.csv", EPISODE_FIELDS, EPISODES)
    archive = records(data / "archive_index.csv", EPISODE_FIELDS, EPISODES)
    geometry = index(read_csv(data / "scene_geometry.csv"), ("scene",), product(SCENES))
    out = {}
    for key in EPISODES:
        mode, seed, scene = key
        p, a, arc, job = paper[key], original[key], archive[key], plan[key]
        model, queue = models[mode, seed], SCENES[scene]
        require(p["correct_lift"] in ("0", "1") and p["success"] in ("0", "1"), "unscored outcome")
        success = p["success"] == "1"
        require(1 <= int(p["steps"]) <= 552 and (success or p["steps"] == "552"), "terminal budget")
        book = f'T_{int(job["order"]):03d}'
        check(p, queue=queue, scene_seed=scene, noise_id="0", protocol_id=ADAPTIVE, source="reuse",
              model_version="adaptive_v1", checkpoint_sha256=model["checkpoint_sha256"], book=book,
              config_hash=job["config_hash"], revision=model["inference_revision"],
              train_split_sha256=model["split_sha256"], rollout_split_sha256=model["split_sha256"],
              tactile_path=str(int(mode == "NF")), target_slot=geometry[scene,]["target_slot"],
              status="valid_success" if success else "valid_timeout",
              reason="shared task success monitor" if success else "policy time limit")
        check(geometry[scene,], group=queue)
        common = {k: p[k] for k in ("steps", "receipt_sha256", "checkpoint_sha256",
                                    "score_sha256", "video_sha256")}
        check(a, **common, success=str(success), deployment_receipt="True",
              split_sha256=model["split_sha256"], **{k: p[k] for k in (
                  "queue", "correct_lift", "revision", "config_hash", "reason",
                  "tactile_path", "trajectory_sha256", "target_slot")})
        tail = f"{TASK}/{mode}_s{seed}/{scene}"
        check(arc, **common, success=str(success), group=queue, key=book, order=job["order"],
              native=f"rollout/{tail}", video=f"media/{tail}/video.mp4", termination=p["reason"],
              score=f"media/{tail}/score.json", frames=str(int(p["steps"]) + 1))
        out[key] = dict(task=TASK, variant=mode, seed=seed, scene=scene, queue=queue,
                        book=book, status=p["status"], correct_lift=p["correct_lift"], success=p["success"],
                        reason=p["reason"], noise_key="recog/07", draw=p["noise_id"],
                        config_hash=p["config_hash"], train_config_hash=model["config_hash"],
                        inference_revision=p["revision"], **common, trajectory_sha256=p["trajectory_sha256"],
                        reset_sha256=p["reset_sha256"], archive_sha256=arc["archive_sha256"],
                        source=f'{ADAPTIVE}/{arc["native"]}/completed.json',
                        score=f'{ADAPTIVE}/{arc["score"]}', video=f'{ADAPTIVE}/{arc["video"]}')
    for field in ("book", "receipt_sha256", "config_hash"):
        require(len({r[field] for r in out.values()}) == 120, f"shared terminal {field}")
    return out


def build(results=RESULTS):
    inputs, frozen, sources = signed_sources(results)
    data, tables = results / ADAPTIVE / "data", results / PAPER / "tables"
    train, rollout = plans(data)
    split = index(read_csv(data / "data_splits.csv"), ("task",),
                  json_task_keys(data))[TASK,]
    check(split, train_demos="80", val_demos="10", train_windows="20933", val_windows="2318",
          nominal_hz="20", condition_dim="9", label_origin="A[t]")
    models = model_rows(data, tables, train, sources, frozen, split)
    episodes = episode_rows(data, tables, rollout, models)
    totals = {}
    for variant, anchor in (("V", (48, 38)), ("NF", (33, 28))):
        rows = [r for r in episodes.values() if r["variant"] == variant]
        values = tuple(sum(int(r[f]) for r in rows) for f in ("correct_lift", "success"))
        require(len(rows) == 60 and values == anchor, f"{variant} anchor mismatch")
        totals[variant] = dict(episodes=len(rows), correct_lift=values[0], success=values[1])
    summary = dict(evidence_revision=BASE, inputs=inputs, adaptive_plan=frozen, split=split,
                   versions={k: sources[k] for k in ("train", "deploy", "sim", "sim2")},
                   counts=totals, reused_models=len(models), reused_episodes=len(episodes),
                   model_keys=len(ROUTES)*len(SEEDS), episode_keys=len(ROUTES)*len(SEEDS)*len(SCENES),
                   scope="Frozen evidence only. Missing from these exports does not authorize dispatch.")
    return models, episodes, summary


def json_task_keys(data):
    return product(json.loads((data / "protocol.json").read_bytes())["task_modes"])


def matrix(models, episodes):
    for variant, route in ROUTES.items():
        for seed in SEEDS:
            for scene in ("", *SCENES):
                asset = episodes.get((variant, seed, scene)) if scene else models.get((variant, seed))
                yield dict(kind="episode" if scene else "model", task=TASK, variant=variant,
                           parent=route.parent, seed=seed, scene=scene, queue=SCENES.get(scene, ""),
                           route_sha256=digest(asdict(route)),
                           evidence="sealed_reuse" if asset else "absent_from_sealed_exports",
                           **{k: asset[k] if asset else "" for k in
                              ("checkpoint_sha256", "config_hash", "receipt_sha256", "source")})
