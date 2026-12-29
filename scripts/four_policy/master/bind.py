"""Master CPU verification. One model, one ledger receipt, no prediction."""
import argparse
import json
from pathlib import Path
import re
import hashlib
import numpy as np

from .fit import publish
from .plan import PHYSICS, U, require, sha, verify_plan


def read(p):
    return json.loads(p.read_text())


def verify(root, key, lease, digest, cache):
    plan = verify_plan(root/"control/frozen_plan.json", digest)
    job, = [j for j in plan["protocol"]["train"] if j["key"] == key]
    require(root.name == plan["run_id"] and re.fullmatch("[a-z0-9_]+", lease), "wrong lease or run")
    c = root/"control"
    logs = c/"fit_evidence"
    stamps = logs/"ledger"/key/lease
    attempt = read(stamps/"entered.json")
    final = read(stamps/"accepted.json")
    d = logs/"leases"/lease
    require(attempt["job"] == job and attempt["plan_sha256"] == digest and attempt["lease"] == lease
            and attempt["phase"] in ("train", "resume", "validate") and read(stamps/"exit.json")["exitcode"] == 0
            and int((d/"exitcode").read_text()) == 0 and (d/"finished").exists(), "unsuccessful job")
    rev, package, uuid = (d/"identity").read_text().split()
    require(rev == attempt["revision"] and uuid == attempt["uuid"]
            and sha(c/"packages"/rev/"source.sha256") == package
            and sha(c/"packages"/(rev+".tar")) == attempt["archive"], "execution source or device")
    folder = root/job["folder"]
    completed = folder/"completed.json"
    stamp, meta = read(completed), read(folder/"manifest.json")
    hashes = stamp["sha256"]
    required = {"manifest.json", "config.json", "order.npy", "progress.jsonl", "losses.npy",
                "model.safetensors", "val.npz", "trained.json", "eval_val.json", "preflight.json"}
    require(required <= hashes.keys() and all(Path(k).name == k and not (folder/k).is_symlink()
            and sha(folder/k) == v for k, v in hashes.items()), "invalid final files")
    require(stamp["steps"] == 8000 == read(folder/"trained.json")["steps"]
            and sha(completed) == final["terminal_sha256"]
            and hashes["model.safetensors"] == final["checkpoint_sha256"], "inconsistent final receipt")
    t, s, m = job["task"], job["seed"], job["method"]
    config = meta["config"]
    require(meta["seed"] == s and meta["task"] == t and meta["policy"] == m and meta["git"] == rev
            and meta["sampler_seed"] == 1000+s and meta["archive"] == attempt["archive"]
            and [meta["train"], meta["val"]] == PHYSICS[t]["windows"]
            and config["steps"] == 8000 and config["batch"] == 128 and config["horizon"] == 16
            and config["state_dim"] == PHYSICS[t]["state"]
            and [config["prefix_start"], config["prefix"]+config["prefix_start"]] == PHYSICS[t]["execute"][m],
            "wrong task, revision, seed, horizon or population")
    order = np.load(folder/"order.npy", allow_pickle=False)
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    records = [json.loads(x) for x in (folder/"progress.jsonl").read_text().splitlines()]
    require(order.shape == (8000, 128) and order.dtype == np.int64 and 0 <= order.min() <= order.max() < meta["train"]
            and hashlib.sha256(order.tobytes()).hexdigest() == stamp["order_sha256"] == meta["order_sha256"]
            and losses.shape == (8000,) and np.isfinite(losses).all()
            and [x["step"] for x in records] == [1, 10, 50, *range(250, 8001, 250)]
            and all(float(losses[x["step"]-1]) == x["loss"] for x in records), "invalid optimizer or samples")
    ev = read(folder/"preflight.json")["evidence"]
    require(ev["updates"] == 0 and ev["batch"] == 128 and ev["reload_max_error"] <= 1e-6
            and set(ev["streams"]) == set(config["keys"]) and len(ev["streams"]) == 4 and
            all(min(row[k] for k in ("input_var", "feature_var", "feature_grad_l2", "param_grad_l2")) > 0
                for row in ev["streams"].values()), "failed VT preflight")
    if t == U:
        from four_policy.uni_vt.worker import verify_archive
        from train_univtac_vt import load_bank
        verify_archive(folder, m, s, load_bank(cache, "cpu"))
    else:
        from four_policy.recog_dp.deploy_check import verify_files
        verify_files(folder, s, final["checkpoint_sha256"])
        require([r["t"] for r in read(folder/"worker_check.json")["requests"]] == [0, 4]
                and stamp["weights"] == "final_ema" and ev["native_prefix_max_error"] <= 1e-6, "native prefix")
        with np.load(folder/"val.npz", allow_pickle=False) as z:
            require(z["predicted"].shape == (2318, 16, 8) and np.isfinite(z["predicted"]).all()
                    and np.array_equal(z["predicted"][:, 1:5], z["native"]), "validation prefix")
    log = logs/"logs"/(lease+".log")
    require("COMPLETE" in log.read_text() and f"EXIT {lease} 0" in log.read_text(), "log not yet final")
    certificate = dict(task=t, method=m, seed=s, train=key, plan_sha256=digest, verified=True, steps=8000,
                       git=rev, source_sha256=package, archive_sha256=attempt["archive"],
                       checkpoint_sha256=final["checkpoint_sha256"], completed_sha256=sha(completed),
                       manifest_sha256=hashes["manifest.json"], validation_sha256=hashes["val.npz"],
                       log_sha256=sha(log), lease=lease, training_hardware=meta["device"])
    out = c/"verified"/(key+".json")
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        require(read(out) == certificate, "another model already certified for that training key")
    else:
        publish(out, certificate)
    print(key, s, "verified", certificate["checkpoint_sha256"], records[-1]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    parser.add_argument("lease")
    parser.add_argument("digest")
    parser.add_argument("--cache", type=Path)
    verify(**vars(parser.parse_args()))
