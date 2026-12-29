"""Recompute standalone deployment and C worker validation errors from files only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import audit, evidence, read, require, sha

SCENES = (*range(9000, 9005), *range(9100, 9115))


def comparison(row, ref, expected):
    t = ref["t"]
    require(row["t"] == t and row["indices"] == [max(0, t-1), t] and
            row["noise_seed"] == ref["noise_seed"] and row["noise_sha256"] == ref["noise_sha256"]
            and row["inputs_equal"] is True and row["noise_equal"] is True
            and row["source_offline_vs_worker_max_abs"] == ref["max_abs"], f"t={t} reference")
    evidence(row["evidence"], ref["noise_seed"])
    require(row["evidence"]["input_sha256"] == ref["input_sha256"], f"t={t} inputs")
    actual = np.asarray(row["actual"], dtype=np.float32)
    require(actual.shape == expected.shape == (16, 8) and np.isfinite(actual).all()
            and np.array_equal(row["actual"], actual) and np.array_equal(row["expected"], expected),
            f"t={t} different source prediction or invalid output")
    delta = actual.astype(np.float64) - expected
    require(np.array_equal(row["delta"], delta), f"t={t} inconsistent signed error")
    metrics = {}
    for name, block in (("full", delta), ("prefix", delta[1:5])):
        peaks = np.max(np.abs(block), axis=0)
        summary = dict(max_abs=float(peaks.max()), joint_max_mrad=float(peaks[:7].max()*1000),
                       gripper_max_abs=float(peaks[7]), max_abs_per_axis=peaks.tolist())
        require(row[name] == summary, f"t={t} incorrect {name} error")
        metrics[name] = summary
    physical = metrics["full"]["joint_max_mrad"] <= 5 and metrics["full"]["gripper_max_abs"] <= .05
    exact = bool((delta == 0).all())
    close = bool(np.allclose(actual, expected, rtol=1e-5, atol=2e-5))
    require(row["physical_close"] is physical and row["exact"] is exact
            and row["native_close"] is close and close, f"t={t} prediction mismatch")
    return dict(t=t, noise_seed=ref["noise_seed"], exact=exact, **metrics)


def verify(path, report, binding, meta, expected, *, standalone=False, scene=None):
    require(path.absolute() == path.resolve(), "linked validation receipt")
    record = read(path)
    result = dict(sha256=sha(path), scene=scene, scene_sealed=False)
    if standalone:
        require(record["task"] == "recog07" and record["policy"] == "diffusion"
                and record["train_seed"] == binding["train_seed"] and record["training_git"] == meta["git"]
                and record["weights_sha256"] == binding["checkpoint_sha256"]
                and record["completed_sha256"] == binding["completed_sha256"]
                and record["training_device"] == meta["device"] and record["torch"] == meta["torch"]
                and record["native_rtol"] == 1e-5 and record["native_atol"] == 2e-5
                and record["check_source_sha256"] == sha(Path(__file__).with_name("deploy_check.py")),
                "unbound standalone comparison")
        result["deployment_device"] = record["deployment_device"]
        payload = record
    else:
        require(all(record[k] == v for k, v in binding.items()) and record["stats"] == meta["stats"],
                "worker bound to a different export or normalization")
        payload = record["preflight"]
        stamp = path.parent / "completed.json"
        if scene is not None and stamp.exists():
            seal = read(stamp)
            require(seal["task"] == "recog07" and seal["method"] == "diffusion"
                    and seal["seed"] == binding["train_seed"] and seal["scene"] == scene
                    and all(seal[k] == v for k, v in binding.items())
                    and seal["sha256"]["worker.json"] == result["sha256"], "unbound scene receipt")
            result["scene_sealed"] = True
    require(payload["episode"] == 1201007 and [r["t"] for r in payload["requests"]] == [0, 4],
            "missing or extra validation requests")
    result["requests"] = [comparison(row, ref, arr) for row, ref, arr in
                          zip(payload["requests"], report["probe"], expected, strict=True)]
    require(payload["passed"] is True, "deployment preflight failed")
    return result


def check(root, seed, workers=(), standalone=(), all_scenes=False):
    report, binding, meta, expected = audit(root, seed)
    base = root / "rollout" / "recog07" / f"diffusion_s{seed}"
    scene_paths = {base / str(scene) / "worker.json": scene for scene in SCENES}
    paths = list(workers) if workers else [p for p in scene_paths if p.is_file()]
    require(paths or standalone, f"s{seed} no deployment or worker evidence")
    require(len(set(paths)) == len(paths) and len(set(standalone)) == len(standalone),
            "duplicate receipt argument")
    records = [verify(p, report, binding, meta, expected, scene=scene_paths.get(p)) for p in paths]
    checks = [verify(p, report, binding, meta, expected, standalone=True) for p in standalone]
    if all_scenes:
        require(len(records) == len(SCENES) and all(r["scene_sealed"] for r in records)
                and {r["scene"] for r in records} == set(SCENES), "incomplete scene bindings")
    # C can cache one validated model and copy its report into several scene folders.
    return dict(**binding, worker_files=len(records), distinct_worker_receipts=len({r["sha256"] for r in records}),
                sealed_scenes=sum(r["scene_sealed"] for r in records), workers=records, standalone=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="local root containing train/ and optionally rollout/")
    p.add_argument("--seed", type=int, choices=range(3), help="default checks all three seeds")
    p.add_argument("--worker", action="append", type=Path, default=[], help="explicit C receipt, requires --seed")
    p.add_argument("--deploy-check", action="append", type=Path, default=[], help="standalone JSON, requires --seed")
    p.add_argument("--all-scenes", action="store_true", help="require 20 worker files bound to 20 scene seals per seed")
    a = p.parse_args()
    if (a.worker or a.deploy_check) and a.seed is None:
        p.error("use --seed to bind explicit files to a single export")
    seeds = range(3) if a.seed is None else [a.seed]
    reports = [check(a.root, s, a.worker, a.deploy_check, a.all_scenes) for s in seeds]
    print(json.dumps(dict(task="recog07", policy="diffusion", exports=reports, passed=True),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
