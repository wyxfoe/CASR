"""Read-only CPU audit of local six-key training archives and deployed endpoint checks.

Call directly with the private run as argument. No model, Torch, simulator or RPC.
An authority retaining resume.pt elsewhere must separately verify that artifact.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


BANKS = {"D_SHORT": "0196220ad68d81dcd8db22391ba11c5ec2b9305d7878f93d44ce779e5ca6fe06",
         "D_CUR": "9d56c76fe47561df98f6d7191a0d6ad7599e9efa4bbef39c75dc72d3fe34a5bc"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_logs(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require([r["step"] for r in rows] == [1, *range(250, 8001, 250)], "gap or duplicate in training log")
    for r in rows:
        step = r["step"]
        phase = max(0, (step-250)/7750)
        expected = 2e-4*min(1, step/250) * (.05 + .95*(1+math.cos(math.pi*phase))/2)
        require(math.isclose(expected, r["lr"], rel_tol=1e-12)
                and math.isfinite(r["grad"]) and math.isfinite(r["loss"]), "optimizer trace mismatch")
    return max(r["peak_bytes"] for r in rows)


def validation(folder):
    """Recompute native RMSE from every stored FP32 prediction with no draw averaging."""
    with np.load(folder/"predictions.npz", allow_pickle=False) as z:
        ids, y, p = z["ids"], z["target"], z["pred"]
    require(ids.shape == (2318, 2) and len(np.unique(ids, axis=0)) == 2318
            and len(np.unique(ids[:, 0])) == 10 and y.shape == (2318, 16, 8)
            and p.shape == (4, *y.shape) and p.dtype == y.dtype == np.float32, "validation coverage")
    mse = np.square(p.astype(np.float64) - y)
    vals = dict(joint_rmse_mrad=1000*math.sqrt(mse[..., :7].mean()),
                gripper_rmse=math.sqrt(mse[..., 7].mean()))
    rec = read(folder/"eval_val.json")
    require(rec["windows"] == len(ids) and rec["draws"] == len(p) and rec["action_elements"] == mse.size
            and all(math.isclose(rec[k], value, rel_tol=1e-12) for k, value in vals.items()),
            "different native validation metrics")
    return dict(**vals, ids_sha256=hashlib.sha256(np.ascontiguousarray(ids)).hexdigest(),
                labels_sha256=hashlib.sha256(np.ascontiguousarray(y)).hexdigest())


def check_replay(proof, mode):
    """Verify per-request and mixed native thresholds. All action positions must pass."""
    rows, mixed = proof["rows"], proof["mixed"]
    expected = [[1201007, t] for t in (0, 4, 52)]
    fields = {"length", "instant", "touch", "current"}
    if mode == "D_SHORT":
        fields.add("past")
    require(proof["valid"] and [[r["episode"], r["t"]] for r in rows] == mixed["keys"] == expected
            and all(r["valid"] and r["exact_singleton"] and 0 <= r["arm_max_mrad"] <= 5
                    and 0 <= r["grip_max"] <= .05 for r in rows), "singleton deployment mismatch")
    require(mixed["valid"] and mixed["observer_exact"] and mixed["length"] == [0, 4, 31]
            and set(mixed["fields"]) == fields and mixed["calls"] == 20
            and mixed["wire_rgb_count"] == (1 if mode == "D_CUR" else 17)
            and mixed["touch_frames"] == 32 and mixed["direct"] and not mixed["correction"],
            "wire or path mismatch")
    maxima = [mixed[n] for n in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation")]
    require(all(0 <= r["arm_max_rad"] <= .005 and 0 <= r["grip_max"] <= .05 for r in maxima),
            "mixed deployment mismatch")
    return dict(arm_max_mrad=max([1000*r["arm_max_rad"] for r in maxima]+[r["arm_max_mrad"] for r in rows]),
                grip_max=max(r["grip_max"] for r in maxima+rows), noise=mixed["noise_sha256"])


def key_audit(root, row, parent):
    mode, seed = row["mode"], int(row["train_seed"])
    folder = root/"train/recog07"/f"{mode}_s{seed}"
    control = root/"control"
    p = read(control/"protocol.json")
    m = read(folder/"manifest.json")
    d = read(folder/"completed.json")
    proof_path = control/f"deploy_recog07_{mode}_s{seed}.json"
    proof = read(proof_path)
    probe_steps = [0, 250, 1000, 4000, 8000]
    required = {"model.pt", "resume.pt", "manifest.json", "train.jsonl", "order.npy", "predictions.npz",
                "eval_val.json", *(f"probes/step{k}.json" for k in probe_steps)}
    require(set(d["sha256"]) == required, "incomplete artifacts")
    resume_here = (folder/"resume.pt").is_file()
    for file in required:
        if file != "resume.pt" or resume_here:
            require(d["sha256"][file] == sha(folder/file), "checksum failure " + file)
    expected = dict(ablation_id=mode, parent_mode="D", spatial_rule="intact",
                    visual_sampling="current" if mode == "D_CUR" else "short")
    for rec in (m, d, proof):
        require(rec["task"] == "recog07" and rec["seed"] == seed and rec["mode"] == mode
                and rec["protocol_sha256"] == sha(control/"protocol.json")
                and all(rec[k] == v for k, v in expected.items()), "training or deployment identity")
    require(proof["train_revision"] == proof["revision"] == m["git"] == d["git"] == p["training_revision"]
            and proof["bank_sha256"] == m["cache_sha256"] == d["cache_sha256"] == BANKS[mode]
            and proof["checkpoint_sha256"] == d["sha256"]["model.pt"]
            and m["split_sha256"] == d["split_sha256"] == p["split_sha256"]
            and m["plan_key"] == row and d["config_hash"] == row["config_hash"] == m["config_hash"]
            and m["source_manifest"] == d["source_manifest"] == p["source_manifest"], "training provenance")
    require(d["steps"] == d["optimizer_steps"] == m["steps"] == 8000
            and m["batch"] == 128 and d["windows"] == 1024000
            and d["params"] == d["trainable"] == d["activity"]["8000"]["n_active"] == 24190218
            and m["site"] == "block1" and m["architecture"] == "adaptive_v1" and m["cond_dim"] == 9
            and m["horizon"] == 16 and m["midpoint"] == 10 and m["draws"] == 4
            and (m["train"], m["val"]) == (20933, 2318) and m["observation"] == "native"
            and m["rng"] == [1000+seed, 2000+seed, 3000+seed]
            and m["init_tensors"] == parent["init_tensors"] and d["streams"] == parent["streams"]
            and m["stats_sha256"] == d["stats_sha256"] == parent["stats_sha256"], "protocol drift")
    order = np.load(folder/"order.npy", allow_pickle=False)
    require(order.shape == (8000, 128) and order.min() >= 0 and order.max() < 20933
            and hashlib.sha256(np.ascontiguousarray(order)).hexdigest() == d["streams"]["order"],
            "sample order mismatch")
    for step in probe_steps:
        marks = read(folder/f"probes/step{step}.json")
        require(len(marks) == 3 and all(
            r["mode"] == mode and set(r["gates"]) == {"gf", "gh"}
            and ("past" in r["sha256"]) == (mode == "D_SHORT")
            and {"touch", "instant", "length", "current"} <= set(r["sha256"])
            and r["step"] == step for r in marks), "probe path mismatch")
    return dict(mode=mode, seed=seed, receipt_sha256=sha(folder/"completed.json"),
                checkpoint_sha256=proof["checkpoint_sha256"], deploy_sha256=sha(proof_path),
                resume_read_back=resume_here, peak_bytes=verify_logs(folder/"train.jsonl"),
                **validation(folder), **check_replay(proof, mode))


def audit(root):
    control = root/"control"
    require(all(sha(control/k) == h for k, h in read(control/"frozen.json").items()),
            "different frozen files")
    with (control/"train_plan.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 6 and {(r["mode"], int(r["train_seed"])) for r in rows}
            == {(m, s) for m in BANKS for s in range(3)}, "training keys")
    parents = read(control/"parents.json")
    out = [key_audit(root, r, parents["D_s"+r["train_seed"]]) for r in rows]
    require(all(len({r[k] for r in out}) == 1 for k in ("ids_sha256", "labels_sha256", "noise")),
            "validation windows, labels or deployment noise changed across training keys")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(audit(parser.parse_args().run), indent=2, allow_nan=False))
