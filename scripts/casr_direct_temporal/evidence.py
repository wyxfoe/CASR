"""Private receipt checks and public, de-identified execution manifests.

All log and binary paths are relative to the run. Storage read-backs are
external, signed observations in the sense of SHA-256 content addressing,
not a credential or an identity signature. No simulator or model code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def require(value, why):
    if not value:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_bytes())


def read(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sums(path):
    lines = path.read_text().splitlines()
    items = {line[66:]:line[:64] for line in lines}
    require(len(items)==len(lines) and all(line[64:66]=="  " for line in lines), "duplicate checksum key")
    return items


def training(root, out, storage):
    ctl = root / "control"
    endpoint = load(ctl / "preflight_recog07.json")
    protocol = sha(ctl / "protocol.json")
    package = (ctl / "pkg").read_text().strip()
    release = (ctl / "release").read_text().strip()
    accepted_path = ctl / "registry" / (release+".json")
    require(sha(accepted_path) == release, "registry altered")
    expected = load(accepted_path)
    require(protocol == endpoint["protocol_sha256"] and package == endpoint["package"], "preflight source")
    require(len(set(endpoint["matched"].values())) == 1 and len(expected) == 6, "matched preflight")
    summary, manifest, used = [], {}, set()
    for row in read(ctl / "train_plan.csv"):
        mode, seed = row["mode"], int(row["train_seed"])
        name = f"{mode}_s{seed}"
        base = root / "train" / "recog07" / name
        reg_path = ctl / "registry" / (name+".json")
        require(name not in used and sha(reg_path) == expected[name], "registered model")
        used.add(name)
        receipt = base / "completed.json"
        done = load(receipt)
        conf = load(base / "manifest.json")
        deploy_path = ctl / f"deploy_recog07_{name}.json"
        deploy = load(deploy_path)
        engineering = load(ctl / f"accepted_{name}.json")
        registry = load(reg_path)
        preflight = endpoint["modes"][mode]
        require(registry["checkpoint_sha256"] == deploy["checkpoint_sha256"] == done["sha256"]["model.pt"]
                and engineering["engineering_accepted"] and engineering["receipt"] == sha(receipt)
                and registry["train_hash"] == conf["config_hash"] == row["config_hash"]
                and conf["protocol_sha256"] == deploy["protocol_sha256"] == protocol
                and endpoint["initial"][name] == conf["init_sha256"], "release identity")
        manifest[str(receipt.relative_to(root))] = sha(receipt)
        manifest[str((base/"train.lock").relative_to(root))] = hashlib.sha256(b"").hexdigest()
        for rel, h in done["sha256"].items():
            path = base / rel
            require(".." not in Path(rel).parts and not Path(rel).is_absolute(), "unsafe relative key")
            manifest[str(path.relative_to(root))] = h
            if rel not in ("model.pt","resume.pt"):
                require(sha(path) == h, "different local training artifacts")
        for label in ("fit", "accept", "deploy"):
            directory = ctl / "leases" / f"{label}_{name}_01"
            require((directory / "exitcode").read_text().strip() == "0"
                    and (directory / "finished").is_file(), "unfinished job")
        require(done["windows"] == 8000*128 and done["optimizer_steps"] == 8000
                and done["activity"]["8000"]["n_active"] == done["params"] == 24190218
                and len(conf["init_tensors"]) == 119
                and preflight["stage2"]["n_active"] == done["params"]
                and sorted(preflight["routes"]) == ["a","f","gf","gh","z"], "training or paths")
        log = [json.loads(line) for line in (base / "train.jsonl").read_text().splitlines()]
        require(log[-1]["step"] == 8000 and np.isfinite([r["loss"] for r in log]).all(), "training log")
        mix = deploy["mixed"]
        require(mix["direct"] and not mix["correction"] and mix["valid"] and mix["observer_exact"]
                and mix["wire_rgb_count"] == (17 if mode=="D_SHORT" else 1)
                and ("past" in mix["fields"]) == (mode=="D_SHORT")
                and {"touch","instant"}.issubset(mix["fields"]), "inference route")
        mix_comparisons = [mix[k] for k in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation")]
        arm = max(r["arm_max_mrad"] for r in deploy["rows"])
        grip = max(r["grip_max"] for r in deploy["rows"])
        arm2 = max(r["arm_max_rad"]*1000 for r in mix_comparisons)
        grip2 = max(r["grip_max"] for r in mix_comparisons)
        require(max(arm,arm2)<=5 and max(grip,grip2)<=.05 and deploy["valid"], "deployment threshold")
        summary.append(dict(mode=mode, seed=seed, device=conf["device"], torch=conf["torch"], cuda=conf["cuda"],
                            steps=done["optimizer_steps"], train_seconds=done["seconds"],
                            logged_peak_bytes=max(r["peak_bytes"] for r in log), named_tensors=len(conf["init_tensors"]),
                            endpoint_active=done["activity"]["8000"]["n_active"],
                            wire_rgb=mix["wire_rgb_count"], field_set="|".join(mix["fields"]),
                            arm_max_mrad=arm, grip_max=grip, mixed_arm_max_mrad=arm2, mixed_grip_max=grip2,
                            train_sha256=done["sha256"]["train.jsonl"], validation_sha256=done["sha256"]["eval_val.json"],
                            predictions_sha256=done["sha256"]["predictions.npz"], endpoint_sha256=sha(receipt),
                            checkpoint_sha256=done["sha256"]["model.pt"], resume_sha256=done["sha256"]["resume.pt"],
                            deployment_sha256=sha(deploy_path), source_sha256=package, model_registry_sha256=release,
                            fit_exit=0, accept_exit=0, deploy_exit=0))
    require(manifest==sums(storage) and used==expected.keys(), "storage-side binary read-back")
    write(out / "training_checks.csv",summary)
    print("matched final binary, log and evidence read-back", len(summary), len(manifest))


def trials(root, out, ledger, renders, archives):
    ctl = root / "control"
    run = load(ctl / "protocol.json")
    signed_plan = read(ctl / "rollout_plan.csv")
    plan = {(p["mode"],p["train_seed"],p["scene_id"]):p for p in signed_plan}
    renderer = {(r["mode"],r["seed"],r["scene"]):r["renderer"] for r in read(renders)}
    require(len(plan)==len(signed_plan)==120 and len(renderer)==720, "grid")
    evidence, execution, archive_index = [], [], {}
    for r in read(ledger):
        mode, seed, scene = k = r["mode"],r["seed"],r["scene"]
        item = dict(mode=mode,seed=seed,scene=scene,origin=r["source"],renderer=renderer[k],
                    revision=r["revision"],config_hash=r["rollout_config_sha256"],attempt=r["attempt"],
                    checkpoint_sha256=r["checkpoint_sha256"],receipt_sha256=r["receipt_sha256"],
                    results_sha256=r["results_sha256"],trajectory_sha256=r["trajectory_sha256"],
                    score_sha256=r["score_sha256"],video_sha256=r["video_sha256"],
                    status=r["status"],success=r["success"],steps=r["steps"],requests=r["requests"],
                    verified_media="historical_receipt",archive_sha256="N/A")
        execution.append(item)
        if k not in plan:
            continue
        p = plan[k]
        base = root / "rollout" / "recog07" / f"{mode}_s{seed}" / scene
        name = f"{mode}_s{seed}_{scene}.json"
        done = load(base/"completed.json")
        final = load(ctl/"finals"/name)
        decoding = load(ctl/"decoded"/name)
        store = load(ctl/"collected"/name)
        require(final["receipt"] == r["receipt_sha256"] == store["receipt_sha256"] == sha(base/"completed.json")
                and final["native"] == r["results_sha256"] and final["success"] == bool(int(r["success"]))
                and final["job"]["order"] == int(p["order"]) and final["job"]["attempt"]==int(p["attempt"])==1
                and final["job"]["config_hash"] == p["config_hash"] == r["rollout_config_sha256"]
                and final["job"]["checkpoint_sha256"] == r["checkpoint_sha256"]
                and done["renderer_revision"] == run["training_revision"] == r["revision"]
                and done["renderer_package_sha256"] == run["source_manifest"], "dispatch proof")
        require(decoding["pts_checked"] and decoding["decoded_frames"]==int(r["steps"])+1
                and decoding["movie_sha256"] == r["video_sha256"] and decoding["fps"]==20
                and store["verified"] and store["mirrors"]==2 and decoding["archive_sha256"]==store["archive_sha256"],
                "frame or archive error")
        expected_path = f"evidence/recog07/{mode}_s{seed}/{scene}.tar.zst"
        require(store["archive"] == expected_path and expected_path not in archive_index, "alias")
        archive_index[expected_path] = store["archive_sha256"]
        item.update(verified_media="full_decode_two_mirrors",archive_sha256=store["archive_sha256"])
        tim = done["timing"]
        evidence.append(dict(mode=mode,seed=seed,scene=scene,renderer=renderer[k],dispatch_order=p["order"],
                             steps=r["steps"],requests=r["requests"],codec=decoding["codec"],fps=decoding["fps"],
                             width=decoding["width"],height=decoding["height"],decoded_frames=decoding["decoded_frames"],
                             pts_checked=decoding["pts_checked"],archive_bytes=store["bytes"],
                             sha256=store["archive_sha256"],members=store["members_verified"],copies=store["mirrors"],
                             official_source_sha256=done["upstream"]["benchmark_sha256"],
                             sim_bundle_sha256=done["renderer_package_sha256"],timing_total_s=tim["total_s"],
                             planning_roundtrip_s=tim["nested_plan_roundtrip_s"],worker_s=tim["nested_worker_s"]))
    require(len(execution)==720 and len(archive_index)==len(evidence)==120 and len(archives)==2,
            "execution coverage")
    require(archives[0].resolve()!=archives[1].resolve() and all(archive_index==sums(path) for path in archives),
            "storage re-read")
    write(out/"execution_manifest.csv", execution)
    write(out/"media_validation.csv", evidence)
    print("storage verified",len(archive_index),sum(int(r["archive_bytes"]) for r in evidence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("training")
    fit.add_argument("--storage", type=Path, required=True)
    closed = sub.add_parser("trials")
    closed.add_argument("--archives", nargs=2, type=Path, required=True)
    closed.add_argument("--ledger", type=Path, required=True)
    closed.add_argument("--renders", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.action == "training":
        training(args.root, args.out, args.storage)
    else:
        trials(args.root, args.out, args.ledger, args.renders, args.archives)
