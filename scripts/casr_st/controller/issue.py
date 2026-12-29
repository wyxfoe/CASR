"""Bind immutable training endpoints to the finite nominal development receipt ledger."""
from __future__ import annotations

import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import socket
import time

from adaptive_plan import authorize, encoded, emit, read, require, sha
from scripts.casr_st.spec import TASK, PARENT, config
from recog07_freeze_rollout_io import publish, sync_dir


def key(mode, seed, scene):
    return f"{mode}_s{seed}_{scene}"


def registry(run, snapshots, target):
    from scripts.casr_st.gates import check_release
    c = run/"control"
    p = read(c/"protocol.json")
    for k in range(3):
        accept = read(snapshots/("expand_recog07.json" if k==0 else f"accepted_s{k}.json"))
        require(accept["engineering_accepted"] and accept["seed"] == k
                and accept["protocol_sha256"] == sha(c/"protocol.json"), "unsigned fit release")
    table = {}
    for mode in PARENT:
        for seed in range(3):
            name = f"{mode}_s{seed}"
            root = run/"train"/TASK/name
            plan = authorize(run,TASK,mode,seed)
            done = read(root/"completed.json")
            proof = read(snapshots/f"deploy_{TASK}_{name}.json")
            signed = read(snapshots/("expand_recog07.json" if seed==0 else f"accepted_s{seed}.json"))
            check_release(run, mode, seed, proof)
            require(signed["pilots"][mode] == sha(root/"completed.json") and
                    done["steps"] == done["optimizer_steps"] == 8000 and
                    done["git"] == p["training_revision"] == proof["train_revision"] and
                    done["config_hash"] == plan["config_hash"] and
                    done["split_sha256"] == p["split_sha256"] and
                    done["cache_sha256"] == proof["bank_sha256"] and
                    done["sha256"]["model.pt"] == proof["checkpoint_sha256"] == sha(root/"model.pt") and
                    all(sha(root/k) == v for k,v in done["sha256"].items() if k!="resume.pt"),
                    "wrong fit or deployment "+name)
            table[name] = dict(checkpoint_sha256=proof["checkpoint_sha256"], revision=proof["revision"],
                               cache_sha256=done["cache_sha256"], train_revision=done["git"],
                               **config(mode), train_hash=done["config_hash"],
                               protocol_sha256=sha(c/"protocol.json"), split_sha256=done["split_sha256"])
    emit(target, encoded(table))
    print(len(table), sha(target))


def schedule(run, signature):
    c = run/"control"
    path = c/"registry/dispatch.json"
    require(sha(path) == signature, "different deployment registry")
    registry = read(path)
    with (c/"rollout_plan.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(PARENT)*60 and len(registry) == len(PARENT)*3 and
            [int(r["order"]) for r in rows] == list(range(len(rows))), "wrong order")
    jobs = []
    for i,row in enumerate(rows):
        mode,seed,scene = row["mode"], int(row["train_seed"]), int(row["scene_id"])
        ref = registry[f"{mode}_s{seed}"]
        require(ref["train_hash"] == row["train_hash"] and ref["ablation_id"] == mode and
                all(ref[k] == v for k,v in config(mode).items()) and row["run_id"] == run.name, "wrong key")
        jobs.append(dict(task=TASK, run_id=run.name, mode=mode, seed=seed, scene=scene, train_seed=seed,
                         scene_seed=scene, group=row["queue"], attempt=1, order=i, config_hash=row["config_hash"],
                         out=str(run/"rollout"/TASK/f"{mode}_s{seed}"/str(scene)), **ref))
    return jobs


def alive(c,session):
    lease = c/"leases"/session
    require((lease/"pid").is_file() and not (lease/"finished").exists()
            and (lease/"identity").read_text().split()[0] == os.environ["CASR_GIT_REVISION"]
            and (lease/"identity").read_text().split()[1] == os.environ["CASR_PACKAGE_SHA256"],
            "no verified renderer")
    os.kill(int((lease/"pid").read_text()), 0)
    return (lease/"identity").read_text().split()[2]


def acknowledge(run, job, directory, claim, issued):
    from adaptive_tac_archive import official
    done = directory/"done.json"
    root = Path(job["out"])
    reply = read(done)
    receipt = read(root/"completed.json")
    expected = ("mode","seed","scene","revision","checkpoint_sha256","group","config_hash","train_hash",
                "ablation_id","parent_mode","visual_sampling","spatial_rule","protocol_sha256","split_sha256","train_revision","cache_sha256")
    require(reply == dict(receipt, ok=True, out=str(root)) and receipt["consumed"]
            and receipt["official_valid"] and receipt["archive_complete"] and not receipt["gaps"]
            and all(receipt[k] == job[k] for k in expected)
            and receipt["renderer_revision"] == os.environ["CASR_GIT_REVISION"], "unverified reply")
    for name,digest in receipt["sha256"].items():
        require((root/name).resolve().is_relative_to(root) and (root/name).is_file(), "missing evidence")
        if not name.startswith("raw/"):
            require(sha(root/name) == digest, "changed terminal "+name)
    row = official(read(root/"results.json"),job)
    require((row["steps"],row["success"],row["reason"]) ==
            (receipt["steps"],receipt["success"],receipt["reason"]), "changed native verdict")
    final = dict(job=job, success=receipt["success"], steps=receipt["steps"], reason=receipt["reason"],
                 receipt=sha(root/"completed.json"), native=sha(root/"results.json"), claimed=issued, time=time.time())
    publish(claim/"completed.json",final)
    publish(run/"control/finals"/(claim.name+".json"),final)
    done.unlink()
    sync_dir(directory)
    print("FINAL", claim.name, final["success"],final["steps"], final["reason"], final["time"],flush=True)


def room_for_next(run, jobs, order):
    """Bound the local RGB backlog. Only pause between episodes, prior to a claim."""
    if shutil.disk_usage(run).free < (10 << 30):
        return False
    if order < 3:
        return True
    earlier = jobs[order-3]
    token = key(earlier["mode"], earlier["seed"], earlier["scene"])
    mark = run/"control"/"collected"/(token+".json")
    if not mark.exists():
        return False
    rec = read(mark)
    require(rec["verified"] and rec["mirrors"] == 2 and rec["members_verified"] and
            rec["key"] == token and rec["receipt_sha256"] == read(
                run/"control"/"finals"/(token+".json"))["receipt"], "unverified archive")
    return True


def issue(run, session, signature, start, end, stop, local_render=False):
    c = run/"control"
    lease = Path(os.environ["CASR_LEASE"])
    lock = (c/"locks"/"dispatcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs = schedule(run, signature)
    require(0 <= start < end <= len(jobs) and (not stop or end == len(jobs)), "invalid range")
    directory = run/f"queue_{session}"
    require(directory.resolve(strict=True).parent == run and lease.parent == c/"leases"
            and "TAC_READY" in (c/"logs"/(session+".log")).read_text(errors="replace"), "unknown session")
    for job in jobs[:start]:
        token = key(job["mode"],job["seed"],job["scene"])
        require(read(c/"finals"/(token+".json"))["job"] == job, "unverified earlier terminal")
    if start >= len(PARENT):
        require(read(c/"registry"/"pilot.json") == {k: read(c/"finals"/(k+".json"))["receipt"]
                for j in jobs[:len(PARENT)] for k in [key(j["mode"],j["seed"],j["scene"])]},
                "master first-scene inspection is missing")
    else:
        require(end <= len(PARENT), "unaccepted expansion")
    for job in jobs[start:end]:
        if local_render:
            require((c/"leases"/session/"kit.sha256").is_file(), "missing desktop renderer provenance")
            while not room_for_next(run, jobs, job["order"]):
                alive(c, session)
                time.sleep(4)
        device = alive(c,session)
        token = key(job["mode"],job["seed"],job["scene"])
        claim = c/"claims"/token
        require(not any(os.path.lexists(directory/x) for x in ("ready.json","active.json","done.json","STOP"))
                and not os.path.lexists(job["out"]) and not (c/"finals"/(token+".json")).exists(),
                "existing grant or closeout")
        authorize(run,TASK,job["mode"],job["seed"],job["scene"])
        claim.mkdir()
        issued = dict(session=session, renderer_gpu=device, host=socket.gethostname(), pid=os.getpid(),
                      lease=lease.name, dispatch=signature, issuer="master", time=time.time())
        publish(claim/"claimed.json",dict(job=job, **issued))
        publish(directory/"ready.json",job)
        print("CLAIM", token, issued["time"],flush=True)
        deadline = time.monotonic()+1200
        running = False
        while True:
            active = (directory/"active.json").exists()
            if active and not running:
                publish(claim/"running.json", dict(renderer=read_pid(c,session), time=time.time()))
                running=True
            if (directory/"done.json").is_file():
                require(read(directory/"done.json").get("ok") is True, "fault, reconcile before reissue")
                if not active:
                    break
            require(time.monotonic()<deadline, "timeout, do not reissue")
            alive(c,session)
            time.sleep(.25)
        acknowledge(run,job,directory,claim,issued)
    if stop:
        (directory/"STOP").touch(exist_ok=False)


def read_pid(c,session):
    return int((c/"leases"/session/"pid").read_text())


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="action",required=True)
    a=modes.add_parser("bind")
    a.add_argument("snapshots",type=Path)
    a.add_argument("target",type=Path)
    a=modes.add_parser("issue")
    for arg,typ in (("session",str),("signature",str),("start",int),("end",int)):
        a.add_argument(arg,type=typ)
    a.add_argument("--stop",action="store_true")
    a.add_argument("--local-render", action="store_true")
    args=vars(cli.parse_args())
    operation=args.pop("action")
    (registry if operation=="bind" else issue)(Path(os.environ["CASR_RUN"]),**args)
