"""Read-only archive receipts and independent native scores. No policy training or rollouts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FR = "runs/fr3_subtasks_20261217"
TM = "runs/bench_dev_20261221"
EV = "runs/timeline64_20261225_111130"
OV = "runs/openvitac_20261215/crossed"
MODES = ("vision", "parallel", "query", "hybrid")
PRIMARY = ("draw", "dispense", "recog07")
SECONDARY = ("cap", "gauze", "recog03")
TAU = (0.0, 0.25, 0.5, 0.75, 1.0)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def checksum(path, expected):
    got = sha(path)
    if got != expected:
        raise ValueError(f"Digest mismatch {path} {got} != {expected}")
    return got


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    with open(path) as f:
        return json.load(f)


def save(path, db):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(db, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def arrays(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **data)


def location(task, mode, seed):
    tag = f"{mode}_s{seed}"
    if task.startswith("recog"):
        cohort = "caps01" if seed == 0 else "caps12"
        return Path(TM)/"policy"/cohort/"recog"/task[-2:]/tag
    return Path(FR)/"models"/"dit02"/task/tag


def read_task(repo, out, task):
    tac = task.startswith("recog")
    source = repo/TM/"cache_v1"/"recog"/task[-2:] if tac else repo/FR/"features"
    cache_digest = sha(source/"complete.json")
    src = load(source/"complete.json")
    transfer = []
    data = {}
    receipts = {}
    if not tac:
        ref = repo/FR/"models"/"dit02"/task/"validation.npz"
        ref_hash = sha(ref)
        index_hash = sha(repo/FR/"index.json")
        with np.load(ref) as raw:
            data.update(ids=raw["ids"], target=raw["target"])
    for seed in range(3):
        for mode in MODES:
            key = f"{mode}_s{seed}"
            d = repo/location(task, mode, seed)
            m = load(d/"manifest.json")
            done = load(d/"completed.json")
            cfg = m["config"]
            for file in ("manifest.json", "progress.jsonl", "policy.pt", "val.npz", "eval_val.json"):
                checksum(d/file, done["sha256"][file])
            with (d/"progress.jsonl").open() as f:
                step = json.loads(list(f)[-1])["step"]
            name = "recog/"+task[-2:] if tac else task
            expect = dict(task=name, mode=mode, site="block1", seed=seed, steps=8000,
                          batch=128, horizon=16, draws=4, midpoint=10, lr=0.0002)
            require(all(cfg.get(k) == v for k, v in expect.items()) and step == 8000, str(d))
            if tac:
                require(cfg["condition_dim"] == 36 and cfg.get("train_view", "full") == "full"
                        and cfg["action_offset"] == 0 and m["cache_sha256"] == cache_digest
                        and m["split_sha256"] == src["split_sha256"], "unexpected TacMind cohort")
            else:
                require(m["index_sha256"] == index_hash and m["validation_sha256"] == ref_hash
                        and m["feature_sha256"] == cache_digest, "bad FR3 reference")
                transfer.append(str((d/"policy.pt").relative_to(repo)))
            with np.load(d/"val.npz", allow_pickle=False) as a:
                if not data:
                    data.update(ids=a["ids"], target=a["target"])
                np.testing.assert_array_equal(a["ids"], data["ids"])
                if tac:
                    np.testing.assert_array_equal(a["target"], data["target"])
                pred = a["native"]
            require(pred.shape == (4, len(data["ids"]), 16, 8), "unexpected native shape")
            sq = (pred.astype("d") - data["target"][None])**2
            data[key+"_joint_mse"] = sq[..., :7].mean((0, 2, 3))
            data[key+"_grip_mse"] = sq[..., 7].mean((0, 2))
            err = np.sqrt([data[key+"_joint_mse"].mean(), data[key+"_grip_mse"].mean()])
            reported = load(d/"eval_val.json")["native"]
            delta = err - [reported["joint"]["chunk"], reported["gripper"]["chunk"]]
            require(np.max(np.abs(delta)) < 1e-10, f"archive RMSE mismatch {key}")
            # Only keep a small native reference for replay. No alternative inputs are prepared.
            data[key+"_ref"] = pred[0, :16]
            same = {k: v for k, v in cfg.items() if k not in ("mode", "seed")}
            common = [same, m["source_sha256"], m["split_sha256"], m["git"], m["train"], m["val"]]
            if not receipts:
                first = common
            require(first == common, f"unmatched {d}")
            receipts[key] = dict(mode=mode, seed=seed, root=str(d.relative_to(repo)),
                                 manifest=m, completed=done, completed_sha256=sha(d/"completed.json"),
                                 step=step, archive_max_rmse_diff=float(abs(delta).max()),
                                 joint_mrad=1000*err[0], gripper=err[1])
        require(len({receipts[f"{mode}_s{seed}"]["completed"].get("order_sha256")
                     for mode in MODES}) == 1, "unequal sample order digests")
    folder = out/"shared"/task
    arrays(folder/"native.npz", **data)
    if transfer:
        (folder/"weights.txt").write_text("".join(k+"\n" for k in transfer))
    save(folder/"models.json", dict(task=task, cache_sha=cache_digest, models=receipts,
                                   native_sha=sha(folder/"native.npz")))
    print(task, len(receipts), len(data["ids"]), cache_digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("tasks", nargs="+", choices=PRIMARY+SECONDARY)
    a = p.parse_args()
    for task in a.tasks:
        read_task(a.repo, a.out, task)
