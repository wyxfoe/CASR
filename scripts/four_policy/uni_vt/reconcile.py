"""CPU handoff checks for a frozen U1 preflight, completed model, or deployment report."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from four_policy.uni_vt import train, worker
from four_policy.uni_vt.audit import check_tensors, noise
from train_univtac_vt import example, load_bank
from univtac_vt_data import EXEC, H, NTRAIN, NVAL, ORDER, SPLIT, start
from univtac_vt_protocol import sha_array
from vt_baselines.common import ARMS, BATCH, STEPS, UNI, check, digest, read, sha, write

JOBS = {train.key(m, s): (m, s) for m in ARMS for s in (1, 2)}
SEALS = ("config.json", "manifest.json", "preflight.json", "order.npy")


def preflight(folder, method, seed, bank):
    job = train.key(method, seed)
    meta, proof = read(folder / "manifest.json"), read(folder / "preflight.json")
    cfg, ev = meta["config"], proof["evidence"]
    check(meta["task"] == cfg["task"] == UNI and meta["policy"] == cfg["arm"] == method and
          meta["seed"] == cfg["seed"] == seed and meta["sampler_seed"] == 1000+seed and
          meta["params"] == train.PARAMS[method] and (meta["train"], meta["val"]) == (NTRAIN, NVAL) and
          meta["entry_sha256"] == sha(train.__file__) and meta["shared"] == worker.source_hashes() and
          meta["lerobot"] == worker.IMPLEMENTATION[method] and meta["split_sha256"] == SPLIT and
          meta["data"] == bank["meta"] and meta["data_sha256"] == digest(bank["meta"]) == train.DATA and
          meta["stats_sha256"] == digest(cfg["stats"]) and digest(cfg) == meta["config_sha256"] and
          digest(dict(cfg, seed=0)) == train.RECIPES[method] and
          sha(folder / "config.json") == worker.CONFIG_FILES[method], f"{job} stage identity")
    order = torch.from_numpy(np.load(folder / "order.npy", allow_pickle=False))
    check(order.shape == (STEPS, BATCH) and order.dtype == torch.int64 and order.min() >= 0 and
          order.max() < NTRAIN and ORDER != meta["order_sha256"] == train.order_sha(order), f"{job} order")
    train.check_proof(proof, meta, order)
    check(0 <= ev["inverse_max_error"] <= 2e-6 and 0 <= ev["state_inverse_max_error"] <= 2e-6 and
          0 <= ev["reload_max_error"] <= 1e-6 and
          (method == "act" or 0 <= ev["fixed_draw_max_error"] <= 1e-6), f"{job} preflight errors")
    return dict(task=UNI, method=method, train_seed=seed, revision=meta["git"], archive=meta["archive"],
                seals={name: sha(folder / name) for name in SEALS},
                initialization_sha256=meta["initialization_sha256"], config_sha256=meta["config_sha256"],
                data_sha256=meta["data_sha256"], split_sha256=SPLIT, stats_sha256=meta["stats_sha256"],
                order_sha256=meta["order_sha256"], sampler_seed=meta["sampler_seed"],
                first_batch_sha256=ev["first_batch_sha256"], zero_updates=ev["updates"] == 0,
                reload_max_error=ev["reload_max_error"], state_inverse_max_error=ev["state_inverse_max_error"],
                inverse_max_error=ev["inverse_max_error"], fixed_draw_max_error=ev.get("fixed_draw_max_error"),
                feature_grad_l2={k: row["feature_grad_l2"] for k, row in ev["streams"].items()})


def cross_check(rows):
    check(rows, "no U1 evidence")
    for field in ("data_sha256", "split_sha256", "stats_sha256"):
        check(len({r[field] for r in rows}) == 1, f"inconsistent {field}")
    for field in ("order_sha256", "first_batch_sha256"):
        check(len({(r["train_seed"], r[field]) for r in rows}) ==
              len({r["train_seed"] for r in rows}) == len({r[field] for r in rows}),
              f"training sampler not paired by seed: {field}")
    check(len({(r["method"], r["train_seed"]) for r in rows}) == len(rows) ==
          len({r["initialization_sha256"] for r in rows}), "duplicate key or shared initialization")


def validation_summary(folder, method, val):
    """Recompute only the existing 65-window validation receipt from stored outputs."""
    recorded = read(folder / "eval_val.json")
    offset = start(method)
    layout = dict(n=NVAL, prefix=EXEC, prefix_start=offset, horizon=H,
                  label="q[t+1:t+9] executed prefix", all_future_slots=H-offset)
    check(all(recorded[k] == v for k, v in layout.items()), "validation units or timing changed")
    prefix = val["predicted"][:, offset:offset+EXEC]
    np.testing.assert_array_equal(val["native"], prefix)
    delta = prefix.astype(np.float64) - val["target"][:, :EXEC]
    check(delta.shape == (NVAL, EXEC, 8) and np.isfinite(delta).all(), "invalid validation prefix")
    joint = float(np.sqrt(np.mean(np.square(delta[..., :7]))) * 1000)
    finger = float(np.sqrt(np.mean(np.square(delta[..., 7]))))
    for field, expected in (("joint_mrad", joint), ("gripper_rmse", finger), ("gripper_rmse_m", finger*.04)):
        check(np.isclose(recorded[field], expected, rtol=1e-12, atol=1e-15), "invalid validation " + field)
    return {k: sha_array(val[k]).tobytes().hex()
            for k in ("ids", "target", "noise_seed", "training_target", "prefix_start", "pad")}


def compare_s0(uni, method, shared):
    folder = uni / "models" / UNI / (method + "_s0")
    files = read(folder / "completed.json")["sha256"]
    check(files["model.safetensors"] == worker.OLD_WEIGHTS[method] and
          all(files[name] == sha(folder / name) for name in ("val.npz", "eval_val.json")),
          "unsealed s0 validation reference")
    with np.load(folder / "val.npz", allow_pickle=False) as data:
        check(validation_summary(folder, method, dict(data)) == shared, "validation inputs differ from s0")
    return files["val.npz"]


def verify_envelope(proof, row, meta):
    """Bind C's outer training and normalization identifiers to its embedded worker probe."""
    if "preflight" in proof:
        check(proof["train_seed"] == row["train_seed"] and
              proof["checkpoint_sha256"] == row["weights_sha256"] and
              proof["completed_sha256"] == row["completed_sha256"] and
              proof["manifest_sha256"] == row["seals"]["manifest.json"] and
              digest(proof["stats"]) == row["stats_sha256"], "unbound worker training receipt")
    report = proof.get("preflight", proof)
    check(report["worker_sha256"] == sha(worker.__file__) and
          report["training_device"] == meta["device"] and report["deployment_device"] and
          all(report[k] == meta[k] for k in ("torch", "diffusers")), "worker source or runtime changed")


def verify_deployment(report, row, val, bank):
    check(report["passed"] and report["training_revision"] == row["revision"] and
          all(report[k] == row[k] for k in ("task", "method", "train_seed", "config_sha256",
                                          "weights_sha256", "data_sha256", "validation_sha256")) and
          (report["atol"], report["rtol"]) == (1e-5, 1e-4), "deployment model or validation mismatch")
    for t, result in zip(worker.ANCHORS, report["checks"], strict=True):
        packet = example(bank, row["method"], NTRAIN+t)
        check((result["episode"], result["t"]) == (83, t) and
              result["rng"] == noise(83, t) == int(val["noise_seed"][t]) and
              result["reference_sha256"] == sha_array(val["predicted"][t]).tobytes().hex() and
              all(result[k+"_sha256"] == sha_array(packet[k]).tobytes().hex() for k in ("raw", "images")) and
              all(result[k]["passed"] is True and np.isfinite(result[k]["max_abs"]) for k in ("full", "prefix")) and
              0 <= result["prefix"]["max_abs"] <= result["full"]["max_abs"] and
              result["full"]["max_abs"] <= report["atol"] + report["rtol"] * float(np.abs(val["predicted"][t]).max()) and
              (result["actual_sha256"] != result["reference_sha256"] or result["full"]["max_abs"] == 0),
              f"deployment input, noise or action mismatch at t={t}")


def reconcile(root, cache, jobs, stage, previous=None, reports=(), s0=None):
    check(stage == "complete" or (not reports and s0 is None), "need complete archives for comparisons")
    reports = [Path(path).resolve() for path in reports]
    bank = load_bank(cache, "cpu")
    records = []
    for job in jobs:
        method, seed = JOBS[job]
        folder = root / "train" / UNI / job
        row = preflight(folder, method, seed, bank)
        if previous is not None:
            ref = previous["jobs"][job]
            check(all(ref[k] == v for k, v in row.items()), f"{job} changed since preflight")
        if stage == "complete":
            meta, weight, val = worker.verify_archive(folder, method, seed, bank)
            check_tensors(folder, method, bank, meta)
            shared = validation_summary(folder, method, val)
            row.update(weights_sha256=weight, completed_sha256=sha(folder / "completed.json"),
                       validation_sha256=sha(folder / "val.npz"), validation_inputs=shared,
                       final_weights=meta["final_weights"], steps=STEPS, deployment=[])
            if s0 is not None:
                row["s0_validation_sha256"] = compare_s0(s0, method, shared)
            for path in reports:
                proof = read(path)
                report = proof.get("preflight", proof)
                if (report["method"], report["train_seed"]) == (method, seed):
                    verify_envelope(proof, row, meta)
                    verify_deployment(report, row, val, bank)
                    row["deployment"].append(sha(path))
        records.append(row)
    cross_check(records)
    if stage == "complete":
        check(len({r["weights_sha256"] for r in records}) == len(records), "terminal weights reused")
    check(sum(len(r.get("deployment", [])) for r in records) == len(set(reports)) == len(reports),
          "duplicate or unbound deployment report")
    return dict(stage=stage, jobs=dict(zip(jobs, records, strict=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="batch root with train/grasp_classify")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--stage", choices=("preflight", "complete"), required=True)
    p.add_argument("--jobs", choices=JOBS, nargs="+", default=list(JOBS))
    p.add_argument("--previous", type=Path, help="earlier preflight JSON from this command")
    p.add_argument("--s0", type=Path, help="original VT uni/ to compare sealed validation inputs")
    p.add_argument("--report", type=Path, action="append", default=[], help="worker CLI or per-episode worker JSON")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = reconcile(args.root, args.cache, args.jobs, args.stage,
                        read(args.previous) if args.previous else None, args.report, args.s0)
    write(args.out, results)
    print("VERIFIED", args.stage, args.jobs, args.out)
