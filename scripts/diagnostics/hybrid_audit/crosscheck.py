"""Verify the original FR3 resampling protocol and all three independent audit records on CPU."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from archive import PRIMARY, checksum, load, require, save, sha, table


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def paired(x, y, ids):
    """Independent per-trajectory sums and crossed matched seed draws as in report_fr3_subtasks."""
    require(x.shape == y.shape == (3, len(ids)), "FR3 needs three paired seeds")
    units = np.unique(ids)
    masks = np.array([ids == u for u in units])
    n = masks.sum(1)
    # Generate the exact same replicates, then reduce by multiplicity rather than fancy indexing.
    rng = np.random.default_rng(20261217)
    ep = rng.integers(len(n), size=(2000, len(n)))
    seed = rng.integers(3, size=(2000, 3))
    w = np.stack([np.bincount(a, minlength=len(n)) for a in ep])
    s = np.stack([np.bincount(a, minlength=3) for a in seed])
    def estimates(arr):
        return np.sum((s @ (arr @ masks.T))*w, axis=1)/(3*(w @ n))
    first, last = estimates(x), estimates(y)
    mse = np.percentile(first-last, [2.5, 97.5])
    rmse = np.percentile(np.sqrt(first)-np.sqrt(last), [2.5, 97.5])
    return dict(mse_gap=x.mean()-y.mean(), lo=mse[0], hi=mse[1],
                rmse_gap=np.sqrt(x.mean())-np.sqrt(y.mean()), rmse_lo=rmse[0], rmse_hi=rmse[1],
                seeds_lower=sum(int(a < b) for a, b in zip(x.mean(1), y.mean(1))),
                trajectories_lower=int(((x-y).mean(0)@masks.T < 0).sum()), trajectories=len(n))


def fr3(root, history):
    ref = read(history/"history_fr3.csv")
    out = []
    for task in ("cap", "draw", "dispense", "gauze"):
        with np.load(root/"shared"/task/"native.npz") as data:
            ids = data["ids"][:, 0]
            for row in (r for r in ref if r["task"] == task):
                metric = row["metric"]
                code, factor = ("joint", 1e6) if metric == "joint" else ("grip", 1)
                x, y = (np.stack([data[f"{method}_s{i}_{code}_mse"] for i in range(3)])*factor
                        for method in (row["reference"], row["minus"]))
                result = paired(x, y, ids)
                for k in ("mse_gap", "lo", "hi", "trajectories"):
                    np.testing.assert_allclose(result[k], float(row[k]), atol=1e-10, rtol=1e-10)
                out.append(dict(task=task, first=row["reference"], second=row["minus"],
                                metric=metric, **result))
    require(len(out) == 16, "FR3 check count")
    return out


def verify(root, summary):
    a = root/"A_code/final"
    for name, digest in load(a/"checksums.json").items():
        checksum(a/name, digest)
    cpu = read(a/"acceptance.csv")
    rows = read(summary/"checkpoints.csv")
    unique = {r["sha256"] for r in rows}
    catalog = {r["sha256"]: r for r in rows if int(r["cond_dim"]) != 35}
    require(len(unique) == 96 and len(rows) == 132 and len(catalog) == len(cpu) == 84 and
            set(catalog) == {r["policy_sha256"] for r in cpu}, "A vs B/C checkpoint coverage")
    for row in cpu:
        info = catalog[row["policy_sha256"]]
        require(row["passed"] == "True" and row["strict_keys"] == "104" and row["exact_sdpa"] == "True",
                "failed CPU check")
        for left, right in (("gate", "raw_gate"), ("config_sha256", "config"),
                            ("params", "params"), ("last_step", "last_step"),
                            ("arm", "mode"), ("seed", "seed")):
            require(row[left] == info[right], f"CPU mismatch {left} vs {right}")
    replay = load(root/"master/precision01/recog03_replay.json")["summaries"]
    high = replay["cuda_high"]
    require(high["all192_max_arm_mrad"] == high["all192_max_grip"] == 0, "non-native H200 replay")
    sensor = load(root/"master/m02_raw01/sensor_checks.json")
    checksum(Path(__file__).with_name("verify_m02.py"), sensor["sha256"])
    require(all(v["unequal"] == 0 for v in sensor["inputs"].values()), "cached feature mismatch")
    full = read(root/"master/m02_raw01/native.csv")
    for name in ("layouts", "shared"):
        archive = read(root/f"master/original5090/{name}.csv")
        selected = [r for r in archive if r["task"] != "m02"]
        require(len(selected) == (12 if name == "layouts" else 36), "SIM-14 coverage")
        require(all(float(r["max_joint_mrad"]) == float(r["max_grip"]) == 0 for r in selected),
                "SIM-14 native mismatch")
        if name == "layouts":
            sparse = [r for r in archive if r["task"] == "m02"]
            require(len(sparse) == 12 and all(int(r["pair_changes"]) == 0 for r in sparse),
                    "sparse M02 pair changes")
    require(len(full) == 12 and all(float(r["max_arm_mrad"]) == float(r["max_grip"]) == 0
                                    and int(r["decisions"]) == 48 for r in full), "M02 native mismatch")
    batch = read(root/"master/batch01/batch_vjp.csv")
    aggregate = [r for r in batch if r["loss"] == "total" and r["space"] == "p"]
    require(len(aggregate) == 90, "expected 3 tasks x 3 seeds x 5 times x 2 splits")
    archive_diffs = {(r["task"], r["mode"], r["seed"]): r for r in rows}
    main = [r for r in rows if r["task"] in PRIMARY]
    return dict(checks_passed=True, cpu_unique=len(cpu), all_unique=len(unique),
                primary_unique=len(main), groups=len(archive_diffs),
                cpu_gate_and_identity=True, m02_exact_blocks=48*len(full),
                m02_native_sha256=sha(root/"master/m02_raw01/native.csv"),
                m02_compact_max_mrad=max(float(r["max_joint_mrad"]) for r in sparse),
                m02_compact_changed_pairs=sum(int(r["pair_changes"]) for r in sparse),
                H200_highest_max_arm_mrad=replay["cuda_highest"]["max_arm_mrad"],
                H200_high_max_arm_mrad=high["all192_max_arm_mrad"],
                batch_p=len(aggregate), batch_direct_larger=sum(float(r["ratio"]) < 1 for r in aggregate),
                batch_against_query=sum(float(r["versus_query"]) < 0 for r in aggregate),
                batch_against_direct=sum(float(r["versus_direct"]) < 0 for r in aggregate),
                batch_min_d_over_q=min(1/float(r["ratio"]) for r in aggregate),
                batch_max_d_over_q=max(1/float(r["ratio"]) for r in aggregate),
                batch_max_mix=max(float(r["mix_error"]) for r in batch),
                batch_max_adderr=max(float(r["add_error"]) for r in batch))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    values = fr3(args.out, args.history)
    review = verify(args.out, args.summary)
    review.update(script=sha(__file__), verified_fr3_estimates=len(values))
    table(args.dest/"fr3_crossed.csv", values)
    save(args.dest/"crosscheck.json", review)
    print(review)


if __name__ == "__main__":
    main()
