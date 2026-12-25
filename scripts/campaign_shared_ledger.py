"""Reconcile hashed run manifests, local files, process receipts and independent per-scene audits."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from itertools import combinations
from pathlib import Path
import subprocess

from campaign_shared import JOBS, ORDER, SCENES, read_job
from campaign_shared_plan import key, missing, read, sha, validate_plan, write


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def check_disjoint(processes):
    """Different GPUs may run in parallel. Simulators must serialize even across cards."""
    seen = set()
    for p in processes:
        k = p["job_id"], p["role"]
        require(k not in seen and int(p["pid"]) > 0 and int(p["exit_code"]) == 0, f"invalid peer {k}")
        seen.add(k)
    for a,b in combinations(processes, 2):
        if a["gpu"] != b["gpu"] and (a["role"],b["role"]) != ("sim","sim"):
            continue
        def times(field):
            return [datetime.fromisoformat(p[field].replace("Z","+00:00")) for p in (a,b)]
        require(max(times("start")) >= min(times("end")), "GPU overlap or concurrent simulators")


def check_agreement(row, alt):
    """Keep all official outcomes, including successful actions with later alarms."""
    for field in ("scene","success","steps","requests","strict_second","strict_all","any_alarm","checkpoint_sha256"):
        expected = row["checkpoint" if field=="checkpoint_sha256" else field]
        require(str(expected) == str(alt[field]), f"disagreement {field}")
    for field,other in (("edited_requests","n_edited_requests"),("lag1","n_edited_lag1"),
                        ("lag4","n_edited_lag4"),("lag8","n_edited_lag8"),
                        ("first_alarm","first_alarm_t"),("first_recovery","recovery_after_alarm_t")):
        require(row[field]==alt[other], f"disagreement {field}")
    for field,other in (("all_mae_mrad","all_mae_mrad"),("second_block_mae_mrad","second_block_mae_mrad"),
                        ("peak_rewrite","max_rewrite_mrad"),("peak_jump","peak_jump_mrad")):
        require(abs(float(row[field])-float(alt[other])) < 1.e-4, f"disagreement {field}")


def evaluate(folder, rows, sealed):
    archive = read(folder/"eval_transfer.json")["job"]["archive"]
    v = folder/"verified"
    m = read(v/"manifest.json")
    job = read_job(folder/"job.json")
    require(m["job"]==job and m["episodes"]==5 and m["archive"]==archive and
            m["exits"]=={"worker":0, "simulator":0}, "verification provenance")
    for name,h in m["files"].items():
        require(sha(v/name)==h, f"bad derived file {name}")
    for name,h in m["scripts"].items():
        require(sha(Path(__file__).with_name(name))==h, f"changed verifier {name}")
    decisions = records(v/"decisions.csv")
    require([x["scene"] for x in m["videos"]]==list(SCENES) and
            [int(x["scene"]) for x in decisions]==list(SCENES), "missing/repeated scenes")
    require(m["successes"]==sum(int(r["success"]) for r in rows) and
            m["requests"]==sum(int(r["requests"]) for r in rows) and
            m["network_calls"]==20*m["requests"], "wrong successes or NFE")
    for alt,media in zip(decisions,m["videos"]):
        scene = media["scene"]
        raw = folder/"sim"/f'{scene}_{job["mode"]}'
        row = next(x for x in rows if int(x["scene"])==scene)
        check_agreement(row,alt)
        seal = next(x for x in sealed if x["scene"]==scene)
        video = media["video"]
        require(all(seal[k]==job[k] for k in job) and media["job"]==job and
                sha(raw/"result.json")==row["receipt"]==media["result"]==seal["receipt"] and
                sha(raw/"trajectory.npz")==seal["trajectory"] and sha(raw/"rgb.zip")==media["source"] and
                seal["success"]==bool(int(row["success"])), "changed episode")
        require(video["sha256"]==sha(v/media["path"]) and not video["black"] and
                video["decoded"]==int(row["steps"])+1 and video["codec_name"]=="h264" and
                video["avg_frame_rate"]=="60/1","missing or incorrect frames")
        yield dict(seal, status="completed", verification=sha(v/"manifest.json"),
                   strict_second=bool(int(row["strict_second"])), strict_all=bool(int(row["strict_all"])),
                   video=str(v/media["path"]),video_sha256=video["sha256"],frames=video["decoded"],
                   task_seconds=int(row["steps"])/60,controller_sha256=sha(raw/"controller.npz"))


def training(folder, expected):
    report = read(folder/"train_verified.json")
    done = folder/"train/completed.json"
    deploy = read(folder/"train_transfer.json")["job"]
    spec = read(Path(read(folder/"train_transfer.json")["slot"])/"job.json")
    require(all(expected[k]==spec[k] for k in ("config_sha256","schema","indices","job_id","run_id")) and
            spec["source_sha"]==report["git"]==deploy["revision"] and spec["checkpoint_sha256"] is None and
            report["completed_sha256"]==sha(done) and report["exit_code"]==0 and
            report["steps"]==read(done)["steps"]==8000 and report["order"]==read(done)["order"]==ORDER and
            sha(folder/"train/policy.pt")==report["checkpoint_sha256"],
            "training provenance changed")
    for name,h in read(done)["sha256"].items():
        require(h==sha(folder/"train"/name), "changed training result")
    return dict(expected, status="completed",source_sha=report["git"],checkpoint_sha256=report["checkpoint_sha256"],
                receipt=sha(done),verification=sha(folder/"train_verified.json"),training_seconds=report["seconds"])


def generate(root, verified, out, partial=False):
    plan = validate_plan(root)
    audit = read(verified/"audit.json")
    require(audit["plan"]==sha(root/"orchestrator/plan.json") and audit["script"]==
            sha(Path(__file__).with_name("campaign_shared_results.py")), "changed master inputs")
    pending = missing(plan, audit["receipts"])
    require(pending==audit["pending"] and (not pending or partial), "pending evaluations")
    processes, episodes = records(verified/"jobs.csv"), records(verified/"episodes.csv")
    check_disjoint(processes)
    ledger = []
    for kind in ("train","evaluate"):
        for job_id in dict.fromkeys(x["job_id"] for x in plan[kind]):
            folder = root.joinpath(*job_id.split("_"))
            if kind=="train":
                spec = next(x for x in plan["train"] if x["job_id"]==job_id)
                ck = read(folder/"train_verified.json")["checkpoint_sha256"]
                if (folder/"job.json").exists():
                    require(ck==read_job(folder/"job.json")["checkpoint_sha256"],"wrong deploy checkpoint")
                rows = [training(folder,spec)]
                roles = ["train"]
                work = "train_"+job_id
            else:
                seals = [x for x in audit["receipts"] if x["job_id"]==job_id]
                if partial and not seals:
                    continue
                rows = list(evaluate(folder,[r for r in episodes if r["run"]==job_id],seals))
                roles = ["model","sim"]
                work = job_id
            peers = [p for p in processes if p["job_id"]==work]
            require(sorted(p["role"] for p in peers)==roles and
                    all(p["source_sha"]==rows[0]["source_sha"] for p in peers), "peer mismatch")
            for r in rows:
                ledger.append(dict(r,kind=kind,process_job=work,archive=peers[0]["archive"],
                                   peers={p["role"]:p for p in peers}))
    n=len(audit["receipts"])
    require(len({key(x) for x in ledger})==len(ledger)==2+n and len(processes)==2+2*n//5,
            "duplicate or missing result")
    successes = sum(x.get("success",False) for x in ledger)
    totals = dict(planned_training=2,complete_training=2,planned_dev=25,complete_dev=n,
                  successes=successes,failures=n-successes,missing=len(pending),
                  frames=sum(r.get("frames",0) for r in ledger),
                  seconds={k:round(sum(float(p["process_seconds"]) for p in processes if p["role"]==k),3)
                           for k in ("train","model","sim")})
    require(successes==audit["successes"],"count mismatch")
    out.mkdir(exist_ok=False,parents=True)
    write(out/"ledger.json",dict(plan_sha256=audit["plan"],audit_sha256=sha(verified/"audit.json"),
                                 totals=totals,rows=ledger,pending=pending,source_sha256=sha(__file__),
                                 version=subprocess.check_output(["git","rev-parse","HEAD"],
                                 cwd=Path(__file__).resolve().parents[1],text=True).strip()))
    cols = ["kind","run_id","job_id","mode","schema","indices","cond_dim","variant","train_seed","scene",
            "status","success","strict_second","strict_all","checkpoint_sha256","config_sha256","source_sha",
            "archive","process_job","output_dir","receipt","verification","trajectory","controller_sha256",
            "video","video_sha256","frames","task_seconds","training_seconds"]
    with (out/"ledger.csv").open("x",newline="") as stream:
        w = csv.DictWriter(stream,cols,extrasaction="ignore",lineterminator="\n")
        w.writeheader()
        w.writerows(ledger)
    print(totals)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","verified","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--partial",action="store_true")
    generate(**vars(parser.parse_args()))
