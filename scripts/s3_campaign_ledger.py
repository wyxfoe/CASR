"""Reconcile the master ledger against frozen Git packages, remote receipts and raw records.

CPU only. This script never invokes a model. Run into a fresh directory after all jobs return.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from itertools import combinations
import subprocess as sp

import numpy as np

from campaign_shared import SCENES, digest
from campaign_shared_ledger import check_disjoint
from campaign_shared_plan import read, sha, write
from s3_campaign_contract import JOBS, LABELS, MODES, OLD_RUN, PAD, VISION, require, vision_job
from s3_campaign_launch import get_pin, spec, stage_dir, transfer_record, verified_model
from s3_campaign_plan import STAGES, check_protocol, draw_keys
from s3_campaign_score import audit, table

TOP = Path(__file__).resolve().parents[1]


def files_ok(manifest, root):
    seen = set()
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ", 1)
        p = Path(name)
        require(not p.is_absolute() and ".." not in p.parts and p not in seen and
                sha(root/p) == h, "hash or duplicate file "+name)
        seen.add(p)
    require(seen, "empty hash list")
    return len(seen)


def verify_archives(run):
    audit = {}
    for role in ("train","eval","probe"):
        pin = get_pin(run,role)
        rev = pin["git"]
        if rev in audit:
            require(pin["archive"] == audit[rev]["archive"], "same revision with changed package")
            continue
        base = run/"orchestrator"/"archives"/rev
        require(sha(base/"source.tar") == pin["archive"], "wrong archive")
        paths = set(sp.check_output(["git","ls-tree","-r","--name-only",rev,"scripts","tacloop"],
                                    cwd=TOP,text=True).splitlines())
        changed = []
        for row in (base/"files.sha256").read_text().splitlines():
            h, p = row.split("  ",1)
            paths.remove(p)
            if sha(TOP/p) != h:
                changed.append(p)
        require(not paths, "incomplete archive")
        audit[rev] = dict(archive=pin["archive"], files=len((base/"files.sha256").read_text().splitlines()),
                          postrun_changes=changed)
    return audit


def moment(t):
    return datetime.fromisoformat(t.replace("Z","+00:00"))


def jobs(run, phase, job):
    slot = stage_dir(run,phase,job)
    work, receipts = transfer_record(run,phase,job)
    require(read(slot/"job.json") == spec(run,phase,job), "job file no longer matches receipts")
    records = []
    for r in receipts:
        side = r["side"]
        peer = slot/side
        meta = peer/"meta"
        count = files_ok(slot/(side+".sha256"),peer)
        process = read(meta/"process.json")
        require(all(r[k] == v for k,v in process.items()) and
                (meta/"identity").read_text().split() == [work["revision"], work["archive"],
                    r["uuid"], work["spec_sha256"], side, "01"] and r["visible"] in ("0",r["uuid"]) and
                int((meta/"python.rc").read_text()) == int((meta/"exit_code").read_text()) == 0,
                "failed process or wrong physical GPU")
        t0, t1 = (meta/"started").read_text().strip(), (meta/"ended").read_text().strip()
        require(moment(t0) <= moment(r["start"]) <= moment(t1) and t1 == r["end"],
                "wrong process times")
        records.append(dict(job_id=work["job"], role=side, phase=phase, attempt="01",
                            source_sha=work["revision"], archive=work["archive"], receipt=r["manifest"],
                            start=t0, process_start=r["start"], end=t1,
                            seconds=round((moment(t1)-moment(r["start"])).total_seconds(),6),
                            gpu=r["uuid"], host=r["host"], pid=r["pid"], exit_code=0, files=count,
                            command=str((meta/"command.txt").relative_to(run))))
    return records


def verify_resources(proc):
    check_disjoint(proc)
    require(len(proc)==10 and len({r["gpu"] for r in proc if r["role"]!="sim"}) <= 3
            and len({r["gpu"] for r in proc if r["role"]=="sim"}) == 1, "unexpected resources")
    for a,b in combinations(proc,2):
        if a["phase"] == b["phase"] == "probe":
            require(max(moment(a["start"]),moment(b["start"])) >= min(moment(a["end"]),moment(b["end"])),
                    "simultaneous offline writers")
    first = min(moment(r["process_start"]) for r in proc)
    last = max(moment(r["end"]) for r in proc)
    return dict(processes=len(proc), first=first.isoformat(), last=last.isoformat(),
                elapsed_seconds=(last-first).total_seconds(),
                occupancy_seconds={k:round(sum(r["seconds"] for r in proc if r["role"]==k),3)
                                   for k in ("train","probe","model","sim")})


def classify(value):
    return "orange" if value < -1 else ("green" if value > 1 else "undetermined")


def offline(run, evidence):
    """Independently recalculate the proxy from physical commands and compare paired noise bytes."""
    dest = run/"probe/records"
    raw = evidence/"runs"/OLD_RUN/"b/s3/inputs"
    paired, items, observed, keys = {}, [], {}, set()
    for phase in STAGES:
        slot = stage_dir(run,"probe",phase)
        files_ok(slot/"records.sha256", dest)
        job = read(slot/"job.json")
        s = read(dest/(phase+".start.json"))
        c = read(dest/(phase+".complete.json"))
        require(s["job"] == job and s["source_sha"] == get_pin(run,"probe")["git"]
                and c["count"] == len(c["receipts"]) == len(draw_keys(phase))
                and c["start_sha256"] == sha(dest/(phase+".start.json")), "probe stage provenance")
        if phase == "vision0":
            require(len(c["replay_max"])==4 and max(c["replay_max"].values()) == 0,
                    "historical Vision is not exact")
        for mode,scene,draw in draw_keys(phase):
            tag = f"{mode}_{scene}_{draw:02d}"
            p = dest/"blocks"/tag
            r = read(p/"receipt.json")
            k = (mode,scene,draw)
            require(k not in keys and k == (r["mode"],r["scene"],r["draw"]) and r["t"]==0
                    and r["run_id"] == run.name and r["stage_sha256"] == digest(s) and
                    sha(p/"receipt.json") == c["receipts"][tag] and
                    sha(p/"result.npz") == r["result_sha256"] and
                    r["weights_sha256"] == job["checkpoint_sha256"], "probe key, weight or checksum")
            keys.add(k)
            if scene not in observed:
                ref = raw/f"b_s3_{scene}_vision_000.npz"
                with np.load(ref) as packet:
                    for field in ("rgb","state","touch"):
                        x = packet[field]
                        np.testing.assert_array_equal(x, np.broadcast_to(x[0],x.shape))
                    observed[scene] = dict(q=packet["state"][-1].astype(float), x=packet["x"],
                                           packet=sha(ref),obs=r["observation_sha256"],
                                           ref=packet["physical"], eps=packet["eps"])
            obs = observed[scene]
            require(r["packet_sha256"] == obs["packet"] and r["observation_sha256"] == obs["obs"],
                    "different observations for same scene")
            with np.load(p/"result.npz") as b:
                np.testing.assert_array_equal(b["x"],obs["x"])
                eps = b["eps"].tobytes()
                require(eps == paired.setdefault((scene,draw),eps),"unpaired noise")
                if draw == 0:
                    np.testing.assert_array_equal(b["eps"],obs["eps"])
                    if mode=="vision":
                        np.testing.assert_array_equal(b["physical"],obs["ref"])
                np.testing.assert_array_equal(b["prefix"],b["physical"][:8])
                for channel, route in (("direct_l2","parallel"),("query_delta_l2","query")):
                    v = b[channel]
                    require(v.shape==(20,) and np.isfinite(v).all() and
                            ((v>0).all() if mode == route else (v==0).all()),"offline path")
                q0 = obs["q"]
                j8,j16 = (b["physical"][[7,15],6].astype(float)-q0[6])*1000
                items.append(dict(mode=mode,scene=scene,draw=draw,goal=PAD[LABELS[scene]],
                                  j8=j8,j16=j16,side=classify(j8),tail=classify(j16),
                                  correct=int(classify(j8)==PAD[LABELS[scene]]),
                                  eps_sha256=r["eps_sha256"],receipt=c["receipts"][tag]))
    require(len(keys)==len(list((dest/"blocks").iterdir()))==480 and
            len(set(paired.values()))==len(paired)==160, "offline total or duplicate noise")
    return items


def group(rows):
    require(sorted(r["scene"] for r in rows)==list(SCENES), "five different scenes required")
    counts = Counter(r["first_pad"] for r in rows)
    result = {k:sum(r[k] for r in rows) for k in
              ("success","strict_second","strict_all","joint","first_correct")}
    for category,n in (("rough",3),("plain",2)):
        group = [r for r in rows if r["choice"]==category]
        require(len(group)==n,"wrong class denominator")
        for key in ("success","first_correct","strict_all","joint"):
            result[f"{category}_{key}"] = sum(r[key] for r in group)
        cnt = Counter(r["first_pad"] for r in group)
        for side in ("green","orange","none"):
            result[f"{category}_{side}"] = cnt[side]
    for key in ("success","first_correct"):
        result[f"balanced_{key}"] = (result["rough_"+key]/3 + result["plain_"+key]/2)/2
    for key in ("first16_mae","all_mae","rewrite8","jump8","block2_mae","max_jump","max_rewrite"):
        result["median_"+key] = np.median([r[key] for r in rows])
    return dict(mode=rows[0]["mode"], total=5, orange=counts["orange"], green=counts["green"],
                neither=counts["none"], **result)


def generate(run, evidence, out):
    check_protocol(run)
    archives = verify_archives(run)
    proc, rows, axes, latency, methods, ledger = [], [], [], [], [], []
    for phase, tasks in (("train", JOBS), ("probe",STAGES), ("eval",JOBS)):
        for task in tasks:
            proc.extend(jobs(run, phase, task))
    resources = verify_resources(proc)
    draws = offline(run,evidence)
    for mode in MODES:
        group_rows, series, timing = audit(evidence,run,mode)
        bundle = (evidence/"runs"/OLD_RUN/"b/s3" if mode=="vision" else run/"eval"/mode/"01")
        job = read(bundle/"job.json")
        history = mode=="vision"
        require(job == (vision_job() if history else verified_model(run,job["job_id"])), "model lineage")
        rows.extend(group_rows)
        latency.extend(timing)
        axes.extend(series)
        this = group(group_rows)
        for k in ("compute_ms","worker_ms"):
            a = np.array([float(x[k]) for x in timing])
            require(np.isfinite(a).all() and (a>0).all(), "invalid timing")
            this[k+"_p50"],this[k+"_p95"] = np.percentile(a,[50,95])
        methods.append(this)
        common = dict(run_id=job["run_id"],job_id=job["job_id"],mode=mode,schema="S3",
                      variant="native",cond_dim=8,seed=0,step=8000,attempt="01",
                      status="reused" if history else "completed",
                      weights_sha256=job["checkpoint_sha256"],config_sha256=job["config_sha256"])
        train = (bundle/"train" if history else run/"train"/mode/"01/train")
        ref = read(train/"manifest.json")
        require(ref["git"]==job.get("train_sha","eeff3582de02394719c878aa3460431dfb739905"),
                "unexpected training revision")
        ledger.append(dict(kind="train",**common,git_sha=ref["git"],scene=None,success=None,
                  trace_sha256=None,receipt_sha256=sha(train/"completed.json"),
                  input_sha256=sha(train/"manifest.json"),relative=str(train.relative_to(evidence))))
        for r in group_rows:
            scene = r["scene"]
            folder = bundle/"sim"/f"{scene}_{mode}"
            receipt = bundle/"inputs"/f"{job['job_id']}_{scene}_{mode}.json"
            ledger.append(dict(kind="episode",**common,git_sha=job["source_sha"],scene=scene,
                  success=r["success"],trace_sha256=r["trace_sha256"],receipt_sha256=r["result_sha256"],
                  input_sha256=sha(receipt),relative=str(folder.relative_to(evidence))))
        for stage in STAGES:
            if STAGES[stage][0] != mode:
                continue
            probe = run/"probe/records"
            ledger.append(dict(kind="probe_"+stage,**dict(common,status="completed",run_id=run.name,
                               job_id="probe_"+stage),git_sha=get_pin(run,"probe")["git"],
                               scene=None,success=None,trace_sha256=None,
                               receipt_sha256=sha(probe/(stage+".complete.json")),
                               input_sha256=sha(probe/(stage+".start.json")),
                               relative=str(probe.relative_to(evidence))))
    require(len({(r["kind"],r["run_id"],r["job_id"],r["scene"]) for r in ledger})==len(ledger)==22,
            "ledger key count")
    n_new = sum(r["mode"]!="vision" for r in rows)
    n_ok = sum(r["success"] for r in rows if r["mode"]!="vision")
    require(len(rows)==15 and n_new==10, "missing or repeated deployment")
    out.mkdir(parents=True,exist_ok=False)
    for filename,data in (("ledger",ledger),("processes",proc),("scores",rows),("primary",methods),
                          ("projection",axes),("timing",latency),("directions",draws)):
        table(out/(filename+".csv"),data)
    result = dict(run_id=run.name, protocol_sha256=sha(run/"protocol.json"), plan_sha256=sha(run/"plan.json"),
                  packages=archives, resources=resources, training=2, closed_started=n_new,
                  closed_complete=n_new, closed_success=n_ok, closed_failed=n_new-n_ok,
                  missing=0, infrastructure_interrupted=0, historical_closed=5,
                  offline_blocks=len(draws), original_draws_included=sum(d["draw"]==0 for d in draws),
                  online_requests_new=sum(x["mode"]!="vision" for x in latency),
                  online_requests_reused=sum(x["mode"]=="vision" for x in latency),
                  validation_note="65 x 4 per trained model, plus three startup windows per peer and software tests. Not probe draws.",
                  files={p.name:sha(p) for p in sorted(out.glob("*.csv"))})
    write(out/"checks.json",result)
    for row in methods:
        print(row["mode"],row["success"],row["strict_all"],row["balanced_first_correct"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run","evidence","out"):
        parser.add_argument("--"+field, type=Path, required=True)
    a=parser.parse_args()
    generate(a.run.resolve(),a.evidence.resolve(),a.out.resolve())
