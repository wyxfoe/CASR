"""One whitelisted key inside one adaptive_lease. No implicit next job."""
from datetime import datetime, timezone
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from .plan import verify_plan, require, U, T, sha


def publish(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def check_folder(d, phase, receipts):
    require(not (d/"completed.json").exists(), "completed model")
    if phase in ("check", "train"):
        require(not d.exists(), "existing attempt requires recovery audit")
        require(not list(receipts.glob("*/accepted.json")), "already accepted")
    else:
        require((d/"manifest.json").is_file(), "no partial job")
        if phase == "validate":
            require((d/"trained.json").is_file(), "missing terminal training stamp")
        else:
            require(not (d/"trained.json").is_file() and
                    (list((d/"resume").glob("step*.pt")) or (d/"recovery/latest.json").is_file()),
                    "missing resume or sealed weights")
    require(not any((p/"entered.json").exists() and not (p/"exit.json").exists()
                    and not (p/"interruption.json").is_file()
                    for p in receipts.iterdir() if p.is_dir()), "unresolved prior attempt")


def command(root, base, job, phase):
    if job["task"] == U:
        module = "four_policy.uni_vt.train"
        cache = base/"vt_baselines_20261228_173154/uni/cache"
        args = ["--root", str(root), "--cache", str(cache), "--method", job["method"], "--phase", phase]
    else:
        require(job["task"] == T and job["method"] == "diffusion" and phase != "check",
                "Recog has a mandatory inline preflight and RNG restoration")
        module = "four_policy.recog_dp.train"
        args = ["--out", str(root/"train"), "--cache", str(root/"cache/recog07")]
        if phase in ("resume", "validate"):
            args.append("--resume")
    return [sys.executable, "-u", "-m", module, *args, "--seed", str(job["seed"])]


def run(key, phase, digest):
    root = Path(os.environ["CASR_RUN"])
    base = Path(os.environ["CASR_BASE"])
    lease = Path(os.environ["CASR_LEASE"])
    require(root.parent == base and lease.parent == root/"control/leases"
            and Path.cwd() == root/"src"/os.environ["CASR_GIT_REVISION"], "wrong run or lease")
    plan = verify_plan(root/"control/frozen_plan.json", digest)
    require(plan["run_id"] == root.name, "wrong run id")
    jobs = {j["key"]: j for j in plan["protocol"]["train"]}
    require(key in jobs, "key not on supplement list")
    job = jobs[key]
    folder = root/job["folder"]
    receipts = root/"control/ledger"/key
    receipts.mkdir(parents=True, exist_ok=True)
    with (receipts/"owner.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_folder(folder, phase, receipts)
        attempt = receipts/lease.name
        attempt.mkdir()
        info = dict(job=job, phase=phase, lease=lease.name, plan_sha256=digest,
                    uuid=os.environ["CASR_GPU_UUID"], revision=os.environ["CASR_GIT_REVISION"],
                    archive=os.environ["CASR_ARCHIVE"], start=datetime.now(timezone.utc).isoformat())
        cmd = command(root, base, job, phase)
        publish(attempt/"entered.json", info)
        rc = subprocess.run(cmd).returncode
        publish(attempt/"exit.json", dict(exitcode=rc, end=datetime.now(timezone.utc).isoformat()))
        require(rc == 0, f"fit failed with exit {rc}")
        if phase != "check":
            data = folder/"completed.json"
            publish(attempt/"accepted.json", dict(terminal_sha256=sha(data),
                    checkpoint_sha256=sha(folder/"model.safetensors")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key")
    p.add_argument("phase", choices=["check", "train", "resume", "validate"])
    p.add_argument("digest")
    run(**vars(p.parse_args()))
