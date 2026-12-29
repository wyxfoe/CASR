"""Consolidate the four mirrored U1 fits and any published worker probes on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np

from four_policy.uni_vt.audit import PAPER, records
from four_policy.uni_vt.reconcile import JOBS, reconcile
from four_policy.uni_vt.worker import ANCHORS
from train_univtac_vt import example, load_bank
from univtac_data import SEEDS
from univtac_vt_data import NTRAIN
from univtac_vt_protocol import CASES, sha_array
from vt_baselines.common import ARMS, STEPS, UNI, check, digest, read, sha, write


def original(directory):
    files = read(directory / "READY")
    check(set(files) == {"summary.json", "episodes.csv", "requests.csv"} and
          all(sha(directory / name) == checksum for name, checksum in files.items()), "changed s0 audit")
    summary = read(directory / "summary.json")
    episodes, requests = (records(directory / name) for name in ("episodes.csv", "requests.csv"))
    keys = {(r["method"], int(r["scene"])) for r in episodes}
    expected = {(r["method"], int(r["scene"]), t) for r in episodes for t in range(0, int(r["steps"]), 8)}
    actual = {(r["method"], int(r["scene"]), int(r["t"])) for r in requests}
    check(keys == {(m, s) for m in ARMS for s in SEEDS} and len(keys) == len(episodes) == summary["unique_episodes"]
          and expected == actual and len(actual) == len(requests) == summary["requests"] == 45
          and all(r["train_seed"] == "0" for r in episodes + requests) and summary["task"] == UNI,
          "s0 coverage")
    return dict(summary, files=files)


def normalized_anchors(uni, directory):
    """Recover exact float32 preprocessing from observed s0 byte values, with no forward pass."""
    lut = np.full((3, 256), np.nan, dtype=np.float32)
    for r in records(directory / "requests.csv"):
        case = f'{int(r["scene"])}_{r["method"]}_tactile'
        check(case in CASES, "unknown archived case")
        path = uni / "sim" / case / "requests" / f'{int(r["t"]):04d}.npz'
        check(sha(path) == r["request_sha256"], "changed s0 worker packet")
        with np.load(path, allow_pickle=False) as z:
            pixels, tables = z["images"], z["lut"]
        # All four views and both methods use the same RGB normalization. Ignore unused LUT slots.
        for i, j, channel in np.ndindex(tables.shape[:3]):
            used = np.bincount(pixels[i, j, :, :, channel].ravel(), minlength=256) > 0
            table = tables[i, j, channel]
            seen = used & np.isfinite(lut[channel])
            np.testing.assert_array_equal(lut[channel, seen], table[seen])
            lut[channel, used] = table[used]
    check(np.isfinite(lut).all(), "incomplete normalization evidence")
    bank = load_bank(uni / "cache", "cpu")
    result = {}
    for method in ARMS:
        result[method] = {}
        for t in ANCHORS:
            packet = example(bank, method, NTRAIN + t)
            pixels = np.moveaxis(packet["images"], -1, 2)
            normalized = np.take_along_axis(lut[None, None, :, None, :], pixels, axis=-1)
            result[method][str(t)] = sha_array(normalized).tobytes().hex()
    return result


def controller(control, job, row):
    """Check the independently reconstructed hashes against the controller's sealed job."""
    key = f"{UNI}_{job}"
    plan = control / "frozen_plan.json"
    certificate = control / "verified" / (key + ".json")
    cert = read(certificate)
    method, seed = JOBS[job]
    planned = [j for j in read(plan)["protocol"]["train"] if j["key"] == key]
    check(len(planned) == 1 and planned[0]["folder"] == f"train/{UNI}/{job}" and
          planned[0]["sampler_seed"] == row["sampler_seed"] and planned[0]["policy"] == PAPER[method] and
          planned[0]["terminal"] == ("ema" if row["final_weights"] == "ema" else "last") and
          all(planned[0][k] == cert[k] for k in ("task", "method", "seed")), "unbound frozen job")
    fields = dict(task=UNI, method=method, seed=seed, train=key, steps=STEPS, git=row["revision"],
                  archive_sha256=row["archive"], checkpoint_sha256=row["weights_sha256"],
                  completed_sha256=row["completed_sha256"], validation_sha256=row["validation_sha256"],
                  manifest_sha256=row["seals"]["manifest.json"], plan_sha256=sha(plan))
    check(cert["verified"] is True and all(cert[k] == v for k, v in fields.items()), "controller digest mismatch")
    lease = cert["lease"]
    check(re.fullmatch("[a-z0-9_]+", lease), "invalid lease name")
    log = control / "fit_evidence" / "logs" / (lease + ".log")
    lines = log.read_text().splitlines()
    check(sha(log) == cert["log_sha256"] and any(x.startswith(f"EXIT {lease} 0 ") for x in lines)
          and any(x.startswith("COMPLETE ") and x.endswith(f"/{UNI}/{job}") for x in lines),
          "wrong completion log")
    return dict(certificate_sha256=sha(certificate), log_sha256=cert["log_sha256"],
                plan_sha256=fields["plan_sha256"], device=cert["training_hardware"])


def probes(paths, job, row, normalized):
    """A worker may be reused in several scenes. Count files separately from distinct probes."""
    by_scene, unique = {}, {}
    for path in paths:
        report = read(path)["preflight"]
        check((report["method"], report["train_seed"]) == JOBS[job] and
              report["weights_sha256"] == row["weights_sha256"], "worker filed under another job")
        check({str(r["t"]): r["normalized_sha256"] for r in report["checks"]} == normalized,
              "encoder inputs differ from s0 preprocessing")
        by_scene[path.parent.name] = sha(path)
        unique[digest(report)] = report
    check(list(by_scene.values()) == row["deployment"], "changed or misplaced worker receipt")
    probes = [item for report in unique.values() for item in report["checks"]]
    return dict(status="verified" if probes else "pending", scenes=by_scene, distinct_reports=len(unique),
                devices=sorted({report["deployment_device"] for report in unique.values()}),
                full_max_abs=max((p["full"]["max_abs"] for p in probes), default=None),
                prefix_max_abs=max((p["prefix"]["max_abs"] for p in probes), default=None),
                identical_blocks=sum(p["reference_sha256"] == p["actual_sha256"] for p in probes),
                checked_blocks=len(probes))


def summarize(root, uni, previous, s0_audit, control=None, require_workers=False):
    old = original(s0_audit)
    old["normalized_anchors"] = normalized_anchors(uni, s0_audit)
    grouped = {job: [p for scene in SEEDS if (p := root / "rollout" / UNI / job / str(scene) / "worker.json").is_file()]
               for job in JOBS}
    reports = [path for paths in grouped.values() for path in paths]
    proof = read(previous)
    check(proof["stage"] == "preflight" and set(proof["jobs"]) == set(JOBS), "incomplete original preflight")
    results = reconcile(root, uni / "cache", list(JOBS), "complete", proof, reports, uni)
    pending = []
    for job, row in results["jobs"].items():
        ref = old["models"][row["method"]]
        check(all(ref[k] == row[k] for k in ("split_sha256", "stats_sha256", "data_sha256")) and
              ref["validation_sha256"] == row["s0_validation_sha256"] and
              all(ref[k] != row[k] for k in ("initialization_sha256", "order_sha256", "weights_sha256")),
              "s0 recipe drift or reused model")
        row["worker"] = probes(grouped[job], job, row, old["normalized_anchors"][row["method"]])
        if row["worker"]["status"] == "pending":
            pending.append(job)
        if control is not None:
            row["controller"] = controller(control, job, row)
    check(not require_workers or not pending, f"waiting for worker probes: {pending}")
    return dict(task=UNI, preflight_sha256=sha(previous), s0=old, jobs=results["jobs"],
                training_keys=len(JOBS), worker_files=len(reports), pending_workers=pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--uni", type=Path, required=True, help="original VT uni/ with cache and s0")
    parser.add_argument("--previous", type=Path, required=True, help="pre-training reconcile JSON")
    parser.add_argument("--s0-audit", type=Path, required=True, help="sealed audit output directory")
    parser.add_argument("--control", type=Path, help="optional controller plan, certificates and training logs")
    parser.add_argument("--require-workers", action="store_true", help="require a probe for each of the four jobs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.root, args.uni, args.previous, args.s0_audit, args.control, args.require_workers)
    write(args.out, report)
    print("U1", report["training_keys"], "fits,", report["worker_files"], "worker files, pending",
          report["pending_workers"], args.out)
