"""CPU-only cross-check of the six local endpoint and deployment receipts.

A receipt digest identifies a checkpoint. Its large binary must separately
pass the storage-side byte verification by the controller before release.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .audit import compare, file_json
from .records import (ADDED, BANK, HISTORICAL, MODES, PARAMETERS, SEEDS, digest, fresh, read, require,
                      save_json, sha256, validate_models, write)


def check_endpoint(run, mode, seed, refs, parents):
    tag = f"{mode}_s{seed}"
    folder = run / "train" / "recog07" / tag
    control = run / "control"
    done_path = folder / "completed.json"
    deploy_path = control / f"deploy_recog07_{tag}.json"
    done = json.loads(done_path.read_bytes())
    hashes = done["sha256"]
    manifest = file_json(folder / "manifest.json", hashes["manifest.json"])
    deploy = json.loads(deploy_path.read_bytes())
    protocol_hash = sha256(control / "protocol.json")
    protocol = json.loads((control / "protocol.json").read_bytes())
    require(all(digest(value) for value in hashes.values()), f"Invalid endpoint hash {tag}")
    sampling = "current" if mode == "D_CUR" else "short"
    variant = dict(ablation_id=mode, parent_mode="D", spatial_rule="intact", visual_sampling=sampling)
    common = dict(task="recog07", mode=mode, seed=seed, protocol_sha256=protocol_hash, **variant)
    cache = BANK["short" if sampling == "short" else "long"]
    compare(protocol["banks"], **{sampling: cache})
    for record in (manifest, done):
        compare(record, **common, cache_sha256=cache, git=protocol["training_revision"], readout=variant,
                steps=8000, params=PARAMETERS["D"], trainable=PARAMETERS["D"], train=20933, val=2318)
    compare(manifest, architecture="adaptive_v1", cond_dim=9, horizon=16, midpoint=10, batch=128,
            rng=[seed+1000, seed+2000, seed+3000], observation="native", draws=4)
    compare(done, optimizer_steps=8000, **{key: manifest[key] for key in
            ("config_hash", "split_sha256", "stats_sha256", "init_sha256", "sensor_sha256")})
    for key in ("D", "D_SPAVG"):
        reference = refs[key, seed]
        source = parents[key] / "train" / "recog07" / f"{key}_s{seed}" / "manifest.json"
        original = file_json(source, reference["manifest_sha256"])
        # An equality check on the full name->digest mapping, not just parameter totals.
        compare(manifest, **{f: original[f] for f in (
            "init_tensors", "init_sha256", "batch", "params", "trainable", "steps", "architecture", "rng",
            "optimizer", "precision", "stats_sha256", "sensor_sha256", "split_sha256", "cond_dim", "midpoint",
            "horizon", "observation", "draws", "train", "val", "probes", "probe_steps")})
        require(hashes["order.npy"] == reference["order_sha256"]
                and all(done["streams"][k] == reference[k+"_digest"] for k in ("order", "tau", "noise")),
                f"Unmatched random streams {tag}")
    log = folder / "train.jsonl"
    require(sha256(log) == hashes["train.jsonl"], "Changed training log")
    history = [json.loads(x) for x in log.read_text().splitlines()]
    require([x["step"] for x in history] == [1, *range(250, 8001, 250)]
            and all(math.isfinite(x[k]) for x in history for k in ("grad", "lr", "loss")), "Training history")
    val = file_json(folder / "eval_val.json", hashes["eval_val.json"])
    compare(val, windows=2318, draws=4, action_elements=2318*4*16*8)
    require(all(math.isfinite(val[k]) and val[k] >= 0 for k in ("joint_rmse_mrad", "gripper_rmse")),
            f"Nonfinite validation {tag}")
    compare(deploy, **common, revision=done["git"], train_revision=done["git"], valid=True,
            bank_sha256=cache, checkpoint_sha256=hashes["model.pt"])
    probes = deploy["rows"]
    require([r["t"] for r in probes] == [0, 4, 52] and all(
        r["episode"] == 1201007 and r["valid"] and r["exact_singleton"]
        and 0 <= r["arm_max_mrad"] <= 5 and 0 <= r["grip_max"] <= .05
        and digest(r["noise"]) and digest(r["target"]) for r in probes), "Deployment tolerance")
    mixed = deploy["mixed"]
    fields = ["current", "length"] + (["past"] if sampling == "short" else []) + ["touch", "instant"]
    compare(mixed, direct=True, correction=False, observer_exact=True, valid=True, calls=20, length=[0, 4, 31],
            fields=fields, touch_frames=32, wire_rgb_count=17 if sampling == "short" else 1)
    compare(json.loads((control / f"accepted_{tag}.json").read_bytes()), engineering_accepted=True,
            task="recog07", mode=mode, seed=seed, protocol_sha256=protocol_hash, receipt=sha256(done_path))
    model = dict(task="recog07", mode=mode, seed=seed, parent_mode="D", visual_sampling=sampling,
                 spatial_rule="intact", source="direct_temporal", steps=done["steps"], batch=manifest["batch"],
                 **{k: done[k] for k in ("params", "git", "config_hash", "split_sha256", "cache_sha256", "init_sha256")},
                 checkpoint_sha256=hashes["model.pt"], receipt_sha256=sha256(done_path),
                 manifest_sha256=hashes["manifest.json"], protocol_sha256=protocol_hash,
                 sensor_sha256=done["sensor_sha256"], order_sha256=hashes["order.npy"],
                 **{k+"_digest": done["streams"][k] for k in ("order", "tau", "noise")},
                 **{"stats_"+k: done["stats_sha256"][k] for k in ("cm", "cs", "ym", "ys")},
                 deploy_receipt_sha256=sha256(deploy_path), inference_git=deploy["revision"],
                 arm_max_mrad=max(r["arm_max_mrad"] for r in probes), grip_max=max(r["grip_max"] for r in probes))
    proof = dict(mode=mode, seed=seed, model_sha256=hashes["model.pt"], log_sha256=hashes["train.jsonl"],
                 steps=done["optimizer_steps"], named_tensors=len(manifest["init_tensors"]),
                 matched_parents="D|D_SPAVG", validation_windows=val["windows"], draws=val["draws"],
                 arm_max_mrad=model["arm_max_mrad"], gripper_max=model["grip_max"],
                 calls=mixed["calls"], touch_frames=mixed["touch_frames"], direct=mixed["direct"],
                 correction=mixed["correction"], fields="|".join(fields), wire_rgb_count=mixed["wire_rgb_count"])
    return model, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("historical-models", "adaptive", "st", "supplement", "out"):
        parser.add_argument("--"+arg, required=True, type=Path)
    args = parser.parse_args()
    references = validate_models(args.historical_models, HISTORICAL)
    parents = {"D": args.adaptive, "D_SPAVG": args.st}
    models, checks = [], []
    for m in ADDED:
        for s in SEEDS:
            model, proof = check_endpoint(args.supplement, m, s, references, parents)
            models.append(model)
            checks.append(proof)
    out = fresh(args.out)
    write(out / "direct_models.csv", models)
    write(out / "endpoint_checks.csv", checks)
    write(out / "models.csv", [*read(args.historical_models), *models])
    merged = validate_models(out / "models.csv", MODES)
    status = dict(endpoint_receipts=len(models), checked_model_keys=len(merged),
                  optimizer_steps=sum(r["steps"] for r in checks),
                  max_arm_mrad=max(r["arm_max_mrad"] for r in checks),
                  max_gripper=max(r["gripper_max"] for r in checks),
                  checkpoint_reference="receipt SHA-256, binary content verified separately by the controller")
    save_json(out / "endpoint_checks.json", status)
    print(json.dumps(status))


if __name__ == "__main__":
    main()
