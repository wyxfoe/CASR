"""Execute exactly one frozen, unclaimed training key under the external UUID lease."""
import csv
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from adaptive_plan import emit, encoded, read, require, sha


def run_one(root, mode, seed):
    control = root / "control"
    key = f"{mode}_s{seed}"
    lease = Path(os.environ["CASR_LEASE"])
    with (control / "train_plan.csv").open() as fp:
        records = [r for r in csv.DictReader(fp) if r["mode"] == mode and r["train_seed"] == seed]
    require(len(records) == 1 and records[0]["task"] == "recog07" and records[0]["run_id"] == root.name,
            "unknown training key")
    row = records[0]
    for name, value in read(control / "frozen.json").items():
        require(sha(control/name) == value, name)
    require(lease.parent == control / "leases", "wrong process lease")
    target = root / "train/recog07" / key
    require(not target.exists(), "training key already present")
    if seed != '0':
        require((control / "expand_recog07.json").is_file(), "await seed 0 acceptance")
    claim = control / "claims" / ("train_" + key)
    claim.mkdir()
    payload = dict(key=row, host=socket.gethostname(), lease=lease.name, gpu=os.environ["CASR_GPU_UUID"],
                   git=os.environ["CASR_GIT_REVISION"], package=os.environ["CASR_PACKAGE_SHA256"],
                   pid=os.getpid(), controller=sha(Path(__file__)), issuer="master")

    def log(state, **kwargs):
        emit(claim/(state+".json"), encoded(dict(**payload, state=state, time=time.time(), **kwargs)))

    log("claimed")
    cmd = ["python", "-u", "scripts/adaptive_train.py", "--run", str(root),
           "--task", "recog07", "--mode", mode, "--seed", seed]
    process = subprocess.Popen(cmd)
    log("running", command=cmd, training_pid=process.pid)
    code = process.wait()
    if code:
        log("blocked", returncode=code)
        raise SystemExit(code)
    path = target / "completed.json"
    record = read(path)
    require(record["mode"] == mode and record["seed"] == int(seed) and
            record["config_hash"] == row["config_hash"] and
            record["steps"] == record["optimizer_steps"] == 8000 and
            record["sha256"]["model.pt"] == sha(target/"model.pt"), "terminal mismatch")
    log("completed", receipt=sha(path), checkpoint=record["sha256"]["model.pt"])


if __name__ == "__main__":
    run_one(Path(os.environ["CASR_RUN"]), *sys.argv[1:])
