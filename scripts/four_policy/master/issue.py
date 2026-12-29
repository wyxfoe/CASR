"""Consume only the explicit list provided by the controller. One outstanding key.

The hard-linked original claim remains after a crash. Acknowledgement can be
resumed separately, but incomplete or ambiguous episodes are never relaunched.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time

from .fit import publish
from .plan import require, sha, verify_plan, PHYSICS, U


def read(path):
    return json.loads(path.read_text())


def sync(parent):
    fd = os.open(parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def alive(c, name, revision):
    lease = c/"leases"/name
    require((lease/"identity").read_text().split()[0] == revision and not (lease/"exitcode").exists(),
            "renderer exited or revision changed")
    require(-30 <= time.time() - int((lease/"heartbeat").read_text()) < 150, "check renderer heartbeat")
    os.kill(int((lease/"pid").read_text()), 0)
    with (c/"logs"/(name+".log")).open(errors="replace") as f:
        require(any("SIM_READY " in line for line in f), "renderer not ready")


def authorize(root, q, job, revision, digest, binding):
    c = root/"control"
    key = job["key"]
    token = c/"permits"/(key+".json")
    final = c/"finals"/(key+".json")
    folder = root/job["out"]
    require(folder.resolve() == folder and not os.path.lexists(folder), "existing output")
    require(not os.path.lexists(token) and not os.path.lexists(final), "existing claim or terminal")
    require(not any(os.path.lexists(q/k) for k in ["active.json", "ready.json", "done.json", "STOP"]),
            "occupied or stopped transport")
    require(binding["train"] == job["train"] and binding["plan_sha256"] == digest and
            binding["seed"] == job["seed"] and binding["method"] == job["method"] and
            binding["task"] == job["task"] and binding["steps"] == 8000 and binding["verified"] is True,
            "wrong authorized checkpoint")
    require(all(re.fullmatch("[0-9a-f]{64}", binding[f]) for f in
                ("checkpoint_sha256", "completed_sha256", "manifest_sha256")), "missing digests")
    published = dict(job, out=str(folder), revision=revision, plan_sha256=digest,
                     checkpoint_sha256=binding["checkpoint_sha256"], manifest_sha256=binding["manifest_sha256"],
                     completed_sha256=binding["completed_sha256"])
    publish(token, published)
    sync(token.parent)
    os.link(token, q/"ready.json")
    sync(q)
    return token


def verify_result(root, job, digest, reply):
    permit = root/"control/permits"/(job["key"]+".json")
    spec = read(permit)
    out = root/job["out"]
    require(spec["plan_sha256"] == digest and spec["out"] == str(out) and
            all(v == spec[k] for k, v in job.items() if k != "out"), "bad claim")
    raw = read(out/"completed.json")
    require(reply == dict(raw, ok=True, out=str(out)), "queue mismatch")
    require(raw["job_sha256"] == sha(permit) and all(raw[n] == spec[n] for n in (
            "task", "method", "seed", "scene", "revision", "checkpoint_sha256", "completed_sha256",
            "manifest_sha256")) and raw["group"] == spec["queue"], "wrong claim, model or revision")
    require(raw["consumed"] and raw["official_valid"] and type(raw["success"]) is bool and
            raw["archive_complete"] and not raw["gaps"], "inspect incomplete archive or official outcome")
    require(0 < raw["steps"] <= PHYSICS[job["task"]]["max_steps"] and raw["frames"] == raw["steps"]+1,
            "control length")
    name = "result.json" if job["task"] == U else "results.json"
    require(sha(out/name) == raw["sha256"][name] and sha(out/"trajectory.npz") ==
            raw["sha256"]["trajectory.npz"], "changed native evidence")
    native = read(out/name)
    if job["task"] == U:
        require(native["scene"] == job["scene"] and native["train_seed"] == job["seed"], "UniVTAC seeds")
    else:
        native, = native["episodes"]
        require(native["seed"] == job["scene"] and native["status"] == "completed"
                and not native["perturbation"]["enabled"], "non-native Recog run")
    require(native["success"] == raw["success"] and native["steps"] == raw["steps"], "verdict mismatch")
    return raw


def acknowledge(root, q, job, digest):
    done = q/"done.json"
    require(not any((q/k).exists() for k in ("ready.json", "active.json")), "not yet idle")
    receipt = root/"control/finals"/(job["key"]+".json")
    row = verify_result(root, job, digest, read(done))
    if receipt.exists():
        require(os.path.samefile(receipt, done), "conflicting acknowledgement")
    else:
        os.link(done, receipt)
        sync(receipt.parent)
    done.unlink()
    sync(q)
    return row


def issue(root, session, task, revision, digest, keys, ack_only=False, stop=False):
    require(root == root.resolve() and re.fullmatch("[a-z0-9_]+", session), "root or lease")
    c = root/"control"
    plan = verify_plan(c/"frozen_plan.json", digest)
    require(plan["run_id"] == root.name and re.fullmatch("[0-9a-f]{40}", revision), "wrong batch")
    jobs = {j["key"]: j for j in plan["protocol"]["rollout"] if j["task"] == task}
    require(len(keys) == len(set(keys)) and set(keys) <= set(jobs) and (keys or stop)
            and (not ack_only or len(keys) == 1), "invalid queue, scope or duplicates")
    q = c/"queues"/session
    for d in ("permits", "finals"):
        (c/d).mkdir(exist_ok=True)
    with (c/"publisher.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in keys:
            job = jobs[key]
            if not ack_only:
                alive(c, session, revision)
                binding = read(c/"verified"/(job["train"]+".json"))
                authorize(root, q, job, revision, digest, binding)
                print("CLAIM", key, time.time(), flush=True)
                start = time.monotonic()
                while not (q/"done.json").exists() or (q/"active.json").exists():
                    require(not (c/"leases"/session/"exitcode").exists() and time.monotonic()-start < 1800,
                            "inspect outstanding claim and official terminal before proceeding")
                    time.sleep(.3)
            row = acknowledge(root, q, job, digest)
            print("FINAL", key, row["success"], row["steps"], row["reason"], time.time(), flush=True)
        if stop:
            require(not any((q/p).exists() for p in ("active.json", "ready.json", "done.json")), "busy")
            publish(q/"STOP", dict(session=session, final_key=keys[-1] if keys else None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("session")
    p.add_argument("task")
    p.add_argument("revision")
    p.add_argument("digest")
    p.add_argument("keys", nargs="*")
    p.add_argument("--ack-only", action="store_true")
    p.add_argument("--stop", action="store_true")
    issue(**vars(p.parse_args()))
