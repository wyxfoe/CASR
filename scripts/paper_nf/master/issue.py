"""Master only: consume an explicit slice of the frozen external ACT keys once.

No scheduler, training, retry, or recovery. A prior claim or even an unsealed
destination requires operator inspection. No import of Isaac or model code.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from inventory import check, digest, equal, GROUPS, read, TM


def fixed(plan, preflight):
    check(plan["new_internal"] == plan["new_training"] == 0 and not plan["offline_nf_repeat"], "scope")
    check(preflight["passed"] and not preflight["resets"] and len(preflight["checks"]) == 9,
          "ACT preflight")
    weights = {r["seed"]: r["checkpoint_sha256"] for r in preflight["inputs"]["models"]}
    jobs = plan["allowed"]
    check(len(jobs) == plan["external_additional_limit"] == 55, "count")
    legal = {(s, t): g for g in ("T1", "T2") for s in range(3) for t in GROUPS[g]
             if not (g == "T1" and s == 0)}
    for r in jobs:
        s, t, g = r["seed"], r["scene"], r["group"]
        check(type(s) is int and type(t) is int and legal.pop((s, t), None) == g, "foreign/duplicate")
        check(r == dict(task=TM, mode="act_tactile", group=g, seed=s, scene=t,
                        checkpoint_sha256=weights[s], book=f"{g}_act_s{s}_{t}"), r)
    check(not legal, "incomplete plan")
    return jobs


def exclusive(path, job):
    with path.open("x", encoding="utf-8") as f:
        json.dump(job, f, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def renderer_alive(control, session, revision):
    d = control / "leases" / session
    check(not (d / "exitcode").exists() and (d / "identity").read_text().split()[0] == revision, session)
    os.kill(int((d / "pid").read_text()), 0)
    with (control / "logs" / (session + ".log")).open(errors="replace") as log:
        check(any("ACT_READY " in line for line in log), "renderer not ready")


def dispatch(n, job, args):
    c = n / "control"
    q = c / "act"
    renderer_alive(c, args.session, args.revision)
    for name in ("ready.json", "done.json", "active.json", "STOP"):
        check(not os.path.lexists(q / name), name)
    folder = n / "rollout" / TM / ("act_tactile_s%d" % job["seed"]) / str(job["scene"])
    check(not os.path.lexists(folder) and folder.resolve() == folder, "occupied scene")
    token = job["book"] + ".json"
    permit = c / "permits" / token
    receipt = c / "finals" / token
    check(not os.path.lexists(receipt), "existing receipt")
    # The claim persists even after an interrupted or invalid submission.
    exclusive(permit, dict(job, out=str(folder), revision=args.revision, plan_sha256=args.plan_sha))
    os.link(permit, q / "ready.json")
    print("CLAIM", job["book"], time.time(), flush=True)
    start = time.monotonic()
    done = q / "done.json"
    while not done.exists() or (q / "active.json").exists():
        check(not (c / "leases" / args.session / "exitcode").exists(), "inspect lease and native result")
        check(time.monotonic() - start < 1800, "no verdict, inspect in place")
        time.sleep(.5)
    msg = read(done)
    check(msg["ok"] and msg["official_valid"] and msg["archive_complete"] and msg["consumed"]
          and not msg["gaps"] and msg["out"] == str(folder), msg.get("error", job["book"]))
    rec = read(folder / "completed.json")
    check(msg == dict(rec, ok=True, out=str(folder)), "transport")
    check(rec["job_sha256"] == digest(permit) and rec["revision"] == args.revision, "identity")
    equal(rec, job, "task mode seed scene checkpoint_sha256 group")
    native = folder / "results.json"
    check(digest(native) == rec["sha256"]["results.json"], "native receipt")
    report = read(native)
    episode, = report["episodes"]
    check(episode["seed"] == job["scene"] and episode["status"] == "completed"
          and episode["success"] is rec["success"] and episode["steps"] == rec["steps"]
          and not episode["perturbation"]["enabled"], "verdict")
    os.link(done, receipt)
    done.unlink()
    print("VERDICT", job["book"], rec["success"], rec["steps"], rec["reason"], time.time(), flush=True)


def run(args):
    n = args.root.resolve(strict=True)
    c = n / "control"
    for d in ("permits", "finals"):
        (c / d).mkdir(exist_ok=True)
    with (c / "publisher.lock").open("a") as fd:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = c / "frozen_plan.json"
        check(digest(source) == args.plan_sha, source)
        jobs = fixed(read(source), read(c / "preflight01.json"))
        check(0 <= args.start < args.stop <= len(jobs), (args.start, args.stop))
        check(args.stop == 1 or (c / "first_media_verified.json").exists(), "first archive required")
        check({f.stem for f in (c / "finals").glob("*.json")} ==
              {j["book"] for j in jobs[:args.start]}, "ledger conflict")
        for job in jobs[args.start:args.stop]:
            check(digest(source) == args.plan_sha, source)
            dispatch(n, job, args)
        if args.stop == len(jobs):
            exclusive(c / "act/STOP", {"completed": len(jobs)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    for name in ("session", "revision", "plan-sha"):
        p.add_argument("--" + name, required=True)
    for name in ("start", "stop"):
        p.add_argument("--" + name, type=int, required=True)
    run(p.parse_args())
