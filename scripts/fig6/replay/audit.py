"""CPU audit of sealed plans, checkpoint receipts, calibration and the 39 source replies."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import authorize, read, require, sha
from .common import (BANK, EVIDENCE, FROZEN_PLAN, LIVE, OUTPUTS, PACKAGE, PUBLIC, REVISION, RUN,
                     TASK, TICKS, arrays, check_array, cpu_only, csv_rows, fingerprint, frozen,
                     match, output_hashes, publish, sha_list, validate_reply, verify_code, write_rows)

PAPER = "paper_nf_20261229_210100"
CHECKPOINTS = "224b821d1a0e28dc8c633e5335a5006a32b3438cc6eb5190a2024f061029cb6b"
REMOTE = "6ff7f71002c265cf69767dce9dd82f178ccf9cfcc7518b9c72b800a50c446659"
REQUESTS = "ddb7d54b38b367cb30799f6fbea7840c82fc740dd90c2dadc6985e2b1f8bfb86"


def catalog(results, run):
    require(run.name == RUN and sha(run / "control/frozen.json") == FROZEN_PLAN,
            "wrong deployment plan")
    public = results / RUN
    live = run / "control/live_final"
    pfiles = sha_list(public / "SHA256SUMS", PUBLIC)
    lfiles = sha_list(live / "SHA256SUMS", LIVE)
    names = ["archive_index", "models", "deployment", "episodes"]
    for name in [f"data/{key}.csv" for key in names] + ["data/sources.json", "checks/snapshot.json"]:
        require(sha(public / name) == pfiles[name], "changed evidence " + name)
    require(sha(live / "snapshot.json") == pfiles["checks/snapshot.json"], "wrong snapshot")
    data = {name: csv_rows(public / "data" / (name + ".csv")) for name in names}
    versions = read(public / "data/sources.json")
    require(versions["deploy"] == dict(revision=REVISION, package_sha256=PACKAGE), "deployment identity")
    checks = results / PAPER / "tables/checkpoint_manifest.csv"
    require(sha(checks) == CHECKPOINTS, "wrong checkpoint manifest")
    return dict(data, sources=versions, live=lfiles, checkpoints=csv_rows(checks))


def verify_models(run, remote, tables, cat):
    bankfile = run / "cache/recog07/complete.json"
    require(sha(bankfile) == BANK, "cache definition")
    bank = read(bankfile)
    inventory = sha_list(remote, REMOTE)
    rows = []
    for reference in tables["weights"]:
        mode, seed = reference["mode"], int(reference["seed"])
        key = dict(task=TASK, mode=mode, seed=seed)
        model = match(cat["models"], **key)
        deploy = match(cat["deployment"], **key)
        public = match(cat["checkpoints"], **key)
        folder = run / "train" / TASK / f"{mode}_s{seed}"
        plan = authorize(run, TASK, mode, seed)
        completed = folder / "completed.json"
        require(sha(completed) == reference["training_receipt_sha256"] == model["receipt_sha256"] and
                all(reference[k] == public[k] for k in reference), "different model table or receipt")
        done = read(completed)
        for name, digest in done["sha256"].items():
            if name in ("model.pt", "resume.pt"):
                continue
            require(sha(folder / name) == digest, "corrupted training receipt asset " + name)
        train = read(folder / "manifest.json")
        release = run / "control" / f"deploy_recog07_{mode}_s{seed}.json"
        require(sha(release) == deploy["sha256"] and deploy["status"] == "valid", "deployment receipt")
        bank_sha = bank["sensor_sha256"]
        d = read(release)
        expected = reference["checkpoint_sha256"]
        storage = f"recog07/{mode}_s{seed}/model.pt"
        local_weight = folder / "model.pt"
        present = local_weight.is_file()
        require(not present or sha(local_weight) == expected, "model bytes mismatch")
        require(all(obj[k] == v for obj in (train, done, d) for k, v in key.items()) and
                inventory[storage] == expected == model["checkpoint_sha256"] == done["sha256"]["model.pt"]
                == d["checkpoint_sha256"] and reference["source"] == RUN + "/train/" + storage and
                train["plan_key"] == plan and train["config_hash"] == done["config_hash"]
                == plan["config_hash"] == model["config_hash"] == reference["config_hash"] and
                train["architecture"] == reference["version"] == "adaptive_v1" and
                train["cond_dim"] == 9 and train["site"] == "block1" and train["midpoint"] == 10 and
                train["horizon"] == 16 and train["batch"] == int(model["batch"]) == 128 and
                int(model["updates"]) == done["steps"] == done["optimizer_steps"] == train["steps"] == 8000 and
                int(model["params"]) == train["params"] == done["params"] == int(public["params"]) and
                train["sensor_sha256"] == reference["sensor_sha256"] == bank_sha and
                d["bank_sha256"] == done["cache_sha256"] == train["cache_sha256"] == model["cache_sha256"] == BANK and
                bank["split_sha256"] == train["split_sha256"] == reference["split_sha256"] == model["split_sha256"] and
                train["source_manifest"] == cat["sources"]["train"]["package_sha256"] and
                d["train_revision"] == train["git"] == done["git"] == model["git"] == cat["sources"]["train"]["revision"]
                and train["stats_sha256"] == done["stats_sha256"] == json.loads(public["norm"]) ==
                {k: model["stats_" + k] for k in ("cm", "cs", "ym", "ys")}
                and d["valid"] and d["device"] == deploy["device"] == "NVIDIA H200" and
                all(r["valid"] and r["exact_singleton"] for r in d["rows"]) and len(d["rows"]) == 3 and
                d["revision"] == deploy["revision"] == reference["inference_version"] == REVISION,
                "checkpoint identity or calibration " + storage)
        rows.append(dict(public, deploy_sha256=deploy["sha256"], cache_sha256=BANK,
                         prior_h200_digest_match=True, train_and_deploy_receipts_match=True,
                         model_bytes_rehashed=present, model_file_status="matched" if present else "unavailable",
                         manifest_sha256=sha(folder / "manifest.json")))
    return rows


def verify_clock(tr, request, history, t):
    indices = list(range(t - 31, t, 2))
    require(request["history_source_indices"] == indices and request["rgb_indices"] == indices + [t]
            and request["current_indices"] == [t] * 4 and request["length"] == 31
            and request["touch_indices"] == list(range(t - 31, t + 1)) and request["executed"] == 4
            and request["time_s"] == t * .05 and request["uses_touch"] == (tr["source_mode"] == "NF")
            and request["t"] == t and request["scene"] == request["scene_seed"] == int(tr["scene"])
            and request["mode"] == tr["source_mode"] and request["revision"] == tr["revision"] == REVISION
            and request["seed"] == request["train_seed"] == int(tr["train_seed"])
            and request["task"] == TASK and request["checkpoint_sha256"] == tr["source_checkpoint_sha256"]
            and history["position"] == "history_only" and history["current_agent"] == history["current_wrist"] == "0"
            and history["mask"] == "1" and history["history_source_indices"] == "|".join(map(str, indices)),
            "wrong identity, clock or history")


def check_plans(run, tr, cat, recordings, histories, fixed):
    """Verify the archived output vectors without evaluating any policy."""
    from adaptive_policy import keyed_noise

    key, mode = tr["archive_key"], tr["source_mode"]
    seed, scene = int(tr["train_seed"]), int(tr["scene"])
    episode = match(cat["episodes"], task=TASK, mode=mode, seed=seed, scene=scene)
    archive = match(cat["archive_index"], key=key)
    plan = authorize(run, TASK, mode, seed, scene)
    live = run / "control/live_final"
    for rel in (f"receipts/{key}.json", f"media/{key}.json"):
        require(sha(live / rel) == cat["live"][rel], "terminal file " + rel)
    receipt = read(live / f"receipts/{key}.json")
    media = read(live / f"media/{key}.json")
    folder = run / "rollout" / TASK / f"{mode}_s{seed}" / str(scene)
    done = read(folder / "completed.json")
    require(receipt["ok"] and done == {k: v for k, v in receipt.items() if k not in ("ok", "out")}
            and done["consumed"] and done["archive_complete"] and done["official_valid"] and not done["gaps"]
            and done["dispatched"]["run_id"] == RUN and done["gate_order"] == ["gf", "gq", "gh"]
            and done["checkpoint_sha256"] == archive["checkpoint_sha256"] == episode["checkpoint_sha256"]
            == tr["source_checkpoint_sha256"]
            and done["dispatched"]["config_hash"] == plan["config_hash"] == episode["config_hash"]
            and done["sha256"]["trajectory.npz"] == tr["trajectory_sha256"] == episode["trajectory_sha256"]
            and sha(folder / "completed.json") == tr["receipt_sha256"] == episode["receipt_sha256"]
            == media["receipt_sha256"] == archive["receipt_sha256"]
            and done["revision"] == episode["revision"] == REVISION
            and archive["archive_sha256"] == media["archive_sha256"] and done["scene"] == scene
            and done["train_seed"] == seed and done["mode"] == mode, "source archive " + key)
    for name, digest in done["code_sha256"].items():
        require(recordings[f"scripts/{name}.py"] == digest, "recording code " + name)
    for name in ("requests.json", "trajectory.npz", "plans.npz", "frames.json"):
        require(sha(folder / name) == done["sha256"][name], "source bytes " + name)
    requests = read(folder / "requests.json")
    trajectory, plans = arrays(folder / "trajectory.npz"), arrays(folder / "plans.npz")
    ticks = np.arange(0, done["steps"], 4)
    require(np.array_equal(plans["t"], ticks) and [r["t"] for r in requests] == ticks.tolist()
            and np.array_equal(trajectory["predicted_chunks"], plans["target"]), "native planning order")
    results = []
    for t in TICKS:
        r, = (row for row in requests if row["t"] == t)
        h = histories[key, t]
        verify_clock(tr, r, h, t)
        expected = match(fixed, archive_key=key, request_t=t)
        require(h["visible_past"] == expected["visible_past"], "different detection record")
        i, = np.flatnonzero(plans["t"] == t)
        reply = {k: plans[k][i] for k in OUTPUTS}
        validate_reply(reply, mode)
        check_array(trajectory["joints"][t], np.float32, (9,), "state")
        hashes = r["input_sha256"]
        require(len(hashes) == 4 and hashes["state"] == fingerprint(trajectory["joints"][t]) and
                hashes["length"] == fingerprint(np.array(31, np.int64)) and
                {k: fingerprint(v) for k, v in reply.items()} == output_hashes(r) and
                fingerprint(keyed_noise(TASK, scene, t, 0).numpy()) == r["noise_sha256"],
                "recorded reply or noise stream")
        results.append(dict(archive_key=key, request_t=t, scene=scene, train_seed=seed, source_mode=mode,
                            queue=tr["queue"], config_hash=plan["config_hash"], steps=done["steps"],
                            receipt_sha256=tr["receipt_sha256"], checkpoint_sha256=tr["source_checkpoint_sha256"],
                            trajectory_sha256=tr["trajectory_sha256"], archive_sha256=archive["archive_sha256"],
                            plans_sha256=done["sha256"]["plans.npz"], requests_sha256=done["sha256"]["requests.json"],
                            **{k + "_sha256": v for k, v in hashes.items()},
                            **{k + "_sha256": v for k, v in output_hashes(r).items()}))
    return results


def calibration(sensor, normfile, jepa, run, models, target):
    """Extract calibration constants only. No model or encoder is instantiated."""
    import torch

    bank = read(run / "cache/recog07/complete.json")
    sensor_sha = sha(sensor)
    require(sensor_sha == bank["sensor_sha256"], "wrong sensor replica")
    (snapshot,) = (jepa / "snapshots").iterdir()
    metadata = bank["metadata"]
    for file, digest in metadata["jepa"].items():
        require(sha(snapshot / file) == digest, "wrong JEPA file")
    src = torch.load(sensor, weights_only=True, map_location="cpu")
    rest, scale = src["rest"].numpy(), src["scale"]
    check_array(rest, np.float32, (2, 28, 16), "rest")
    require(fingerprint(rest) == metadata["calibration"]["rest_sha256"] and
            scale == metadata["calibration"]["scale"] > 0, "wrong tactile calibration")
    # A byte-identical normalization copy may be held in another sealed training package.
    # mmap avoids paging in unrelated policy tensors. Only 'norm' is accessed.
    norm_digest = sha(normfile)
    other = read(normfile.parent / "completed.json")
    require(norm_digest == other["sha256"]["model.pt"] and other["task"] == TASK and
            other["split_sha256"] == bank["split_sha256"], "wrong calibration container")
    raw = torch.load(normfile, weights_only=True, map_location="cpu", mmap=True)["norm"]
    norm = {k: v.numpy() for k, v in raw.items()}
    norm_hashes = {k: fingerprint(v) for k, v in norm.items()}
    require(len(norm_hashes) == 4 and all(json.loads(m["norm"]) == norm_hashes for m in models),
            "normalization bytes not identical to all six sealed receipts")
    for k in ("cm", "cs", "ym", "ys"):
        check_array(norm[k], np.float32, (9 if k.startswith("c") else 8,), k)
    source = dict(sensor_sha256=sensor_sha, calibration=metadata["calibration"], jepa=metadata["jepa"],
                  norm_source="sealed copy of training statistics", norm_container_sha256=norm_digest,
                  norm_container_mode=other["mode"], norm_container_seed=other["seed"],
                  norm_sha256=norm_hashes, all_six_tensor_hashes_matched=True,
                  vision_mean=[.485, .456, .406], vision_std=[.229, .224, .225])
    with publish(target, source) as work:
        np.savez(work / "normalization.npz", **norm, rest=rest, scale=np.float64(scale),
                 vision_mean=np.array(source["vision_mean"]), vision_std=np.array(source["vision_std"]))
        write_rows(work / "normalization.csv", [
            dict(field=k, index=i, value=float(x)) for k, a in norm.items() for i, x in enumerate(a)])
        for i, side in enumerate(("left", "right")):
            np.savetxt(work / f"{side}_reference.csv", rest[i], delimiter=",", fmt="%.17g")


def audit(args):
    cpu_only()
    run, paper = args.run, args.paper
    tables = frozen(args.reference)
    cat = catalog(args.results, run)
    code = run / "control/packages" / REVISION
    deployed = verify_code(code, args.backbone)
    recorder = cat["sources"]["sim2"]
    src = run / "control/packages" / recorder["revision"]
    recordings = sha_list(src / "source.sha256", recorder["package_sha256"])
    for name, value in recordings.items():
        if name.startswith("scripts/"):
            require(sha(src / name) == value, "recorder source " + name)
    models = verify_models(run, paper / "M/adaptive_remote.sha256", tables, cat)
    path = args.results / PAPER / "timeline/history/history_requests.csv.gz"
    require(sha(path) == REQUESTS, "wrong request visibility table")
    with gzip.open(path, "rt") as stream:
        keys = {tr["archive_key"] for tr in tables["trajectories"]}
        h = {(r["key"], int(r["t"])): r for r in csv.DictReader(stream)
             if r["key"] in keys and int(r["t"]) in TICKS}
    records = []
    for tr in tables["trajectories"]:
        records.extend(check_plans(run, tr, cat, recordings, h, tables["requests"]))
    require(len(records) == 39 and len(models) == 6, "incomplete inventory")
    calibration(args.sensor, args.normfile, args.jepa, run, models, args.out / "02_inputs/calibration")
    meta = dict(evidence=EVIDENCE, revision=REVISION, package_sha256=PACKAGE, prior_remote_sha256=REMOTE,
                source_files=len(deployed), model_receipts=len(models), live_sha256=LIVE,
                model_files_rehashed=sum(m["model_bytes_rehashed"] for m in models),
                native_plans=len(records), recorded_gate_order=["gf", "gq", "gh"],
                recorder_revision=recorder["revision"], historical_data_only=True)
    with publish(args.out / "06_data/replay_audit", meta) as work:
        write_rows(work / "models.csv", models)
        write_rows(work / "source_requests.csv", records)
        write_rows(work / "deployment.csv", [dict(file=k, sha256=v) for k, v in sorted(deployed.items())])
    print(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "paper", "results", "reference", "backbone", "sensor", "jepa", "normfile", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
