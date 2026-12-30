"""Claim one signed training key. No controller, GPU allocation or automatic retries."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from adaptive_plan import TM, authorize, emit, encoded, read, require, sha
from . import MODES, execution


def resume_point(target, row):
    """Recover only an intact, externally reviewed checkpoint without later logged updates."""
    import torch
    from recog07_freeze_train_resume import schedule
    info = read(target/"manifest.json")
    checkpoint = target/"resume.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    step = ck["step"]
    seen = [json.loads(line)["step"] for line in (target/"train.jsonl").read_text().splitlines()]
    require(info["plan_key"] == row and ck["manifest"] == sha(target/"manifest.json")
            and 0 < step <= 8000 and ck["schedule"] == schedule(step)
            and seen == [1, *range(250, step+1, 250)] and seen[-1] == step
            and ck["order"].shape == (step, 128) and ck["noise"].shape == (step, 128, 16, 8)
            and ck["tau"].shape == (step, 128) and len(ck["rng"]["independent"]) == 3
            and ck["rng"]["cuda"] is not None and ck["optimizer"]["state"]
            and all(int(x["step"]) == step for x in ck["optimizer"]["state"].values()),
            "interrupted state is not a committed training boundary")
    return {"resume_step": step, "resume_sha256": sha(checkpoint)}


def terminal(target, row):
    done = read(target/"completed.json")
    require(done["task"] == TM and done["mode"] == row["mode"]
            and done["seed"] == int(row["train_seed"]) and done["parent_mode"] == "D"
            and done["config_hash"] == row["config_hash"]
            and done["steps"] == done["optimizer_steps"] == 8000 and done["windows"] == 8000*128
            and done["params"] == done["trainable"] == 24190218
            and (done["train"], done["val"]) == (20933, 2318)
            and all(done["sha256"][k] == sha(target/k)
                    for k in ("model.pt", "manifest.json", "predictions.npz", "train.jsonl", "eval_val.json")),
            "invalid terminal training receipt")
    return {"receipt": sha(target/"completed.json"), "checkpoint": done["sha256"]["model.pt"]}


def run_one(run, mode, seed, resume=False):
    lease = execution(run, TM)
    row = authorize(run, TM, mode, seed)
    require(mode in MODES and type(seed) is int and seed in range(3)
            and row["run_id"] == run.name and int(row["steps"]) == 8000 and int(row["batch"]) == 128,
            "outside authorized training grid")
    control = run/"control"
    pre = read(control/"preflight_recog07.json")
    require(pre["protocol_sha256"] == sha(control/"protocol.json") and set(pre["modes"]) == set(MODES)
            and pre["git"] == os.environ["CASR_GIT_REVISION"] and pre["package"] == os.environ["CASR_PACKAGE_SHA256"],
            "unverified forward preflight")
    key = f"{mode}_s{seed}"
    target = run/"train"/TM/key
    claim = control/"claims"/f"train_{key}"
    require(not (target/"completed.json").exists(), "immutable completed training")
    if resume:
        require(read(claim/"claimed.json")["key"] == row, "no matching original training claim")
    else:
        require(not target.exists(), "training key already exists")
        claim.mkdir(parents=True, exist_ok=False)
    with (claim/"job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (target/"completed.json").exists(), "training finished during claim")
        directory = claim
        restart = {}
        if resume:
            restart = resume_point(target, row)
            directory = claim/("resume_" + lease.name)
            directory.mkdir()
        payload = dict(key=row, host=socket.gethostname(), lease=lease.name, gpu=os.environ["CASR_GPU_UUID"],
                       git=os.environ["CASR_GIT_REVISION"], package=os.environ["CASR_PACKAGE_SHA256"],
                       pid=os.getpid(), controller=sha(Path(__file__)), issuer="master", **restart)

        def log(state, **extra):
            emit(directory/(state+".json"), encoded(dict(**payload, state=state, time=time.time(), **extra)))

        log("claimed")
        cmd = [sys.executable, "-u", "scripts/adaptive_train.py", "--run", str(run),
               "--task", TM, "--mode", mode, "--seed", str(seed)]
        try:
            child = subprocess.Popen(cmd, pass_fds=(lock.fileno(),))
            log("running", command=cmd, training_pid=child.pid)
            code = child.wait()
            if code:
                log("blocked", returncode=code)
                raise SystemExit(code)
            log("completed", **terminal(target, row))
        except Exception as exc:
            log("blocked", error=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--resume", action="store_true", help="only after infrastructure review")
    args = parser.parse_args()
    run_one(Path(os.environ["CASR_RUN"]), args.mode, args.seed, args.resume)
