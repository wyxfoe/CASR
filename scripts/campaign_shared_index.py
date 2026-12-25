"""Publish compact, relative-path tables and a portable video catalog from approved evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from campaign_shared import JOBS
from campaign_shared_census import export
from campaign_shared_ledger import records, require
from campaign_shared_plan import read, sha, write


def derivations(root,checked):
    """Reject post-run source changes to the active training/serving files."""
    src=Path(__file__).resolve().parent
    peers=records(checked/"jobs.csv")
    known={}
    for revision in set(p["source_sha"] for p in peers):
        archive=root/"orchestrator/archives"/revision
        entries=[line.split("  ",1) for line in (archive/"files.sha256").read_text().splitlines()]
        for digest,path in entries:
            require(sha(src.parent/path)==digest,"modified source after run "+path)
        known[revision]=len(entries)
    started={(p.parent.parent.name,p.parent.name) for p in (root/"orchestrator/jobs").glob("*/*/started.json")}
    require(started=={(p["job_id"],p["attempt"]) for p in peers},"unaccounted execution attempt")
    require(len(started)==7 and Counter(p["role"] for p in peers)==dict(train=2,model=5,sim=5),
            "peer count mismatch")
    for p in peers:
        path=root/"orchestrator/jobs"/p["job_id"]/p["attempt"]
        meta=path/p["role"]/"meta"
        process=read(meta/"process.json")
        require(process["pid"]==int(p["pid"]) and process["uuid"]==p["gpu"] and
                process["rev"]==p["source_sha"] and read(path/"returned.json")["ok"] and
                int((meta/"exit_code").read_text())==int((meta/"python.rc").read_text())==0,
                "nonzero or wrong peer")
    return known,peers


def requests(root):
    result=[]
    for job,(mode,schema) in JOBS.items():
        folder=root.joinpath(*job.split("_"))
        report=read(folder/"verified/manifest.json")
        proof=read(folder/"inputs/inputs.json")
        raw=records(folder/"verified/requests.csv")
        require(len(raw)==report["requests"] and sum(int(x["calls"]) for x in raw)==report["network_calls"]
                and all(int(x["calls"])==20 for x in raw),"network count")
        require(all(x["mode"]==mode and x["schema"]==schema and x["job_id"]==job for x in raw)
                and proof["fusion"]==mode,"identity failure")
        row=dict(job=job,mode=mode,schema=schema,params=report["params"],device=proof["device"],
                 requests=len(raw),calls=report["network_calls"],preflight_steps=3,
                 max_validation_arm_mrad=max(x["arm_mrad"] for x in report["preflight"]),
                 max_validation_finger_um=max(x["finger_um"] for x in report["preflight"]))
        for k in ("query_l2","direct_l2","compute_ms","worker_ms"):
            vals=np.array([float(a[k]) for a in raw])
            require(np.isfinite(vals).all(),"invalid measurements")
            if k.endswith("_l2"):
                active=mode=="hybrid" or mode==("query" if k=="query_l2" else "parallel")
                require((vals>0).all() if active else (vals==0).all(),"wrong active pathway")
            for q in (0,50,95,100):
                row[k+"_p"+str(q)]=float(np.percentile(vals,q))
        result.append(row)
    return result


def references(root, episodes, ledger, vision):
    """Never infer success or count a trial from a movie. Join media by result hash."""
    assets=root/"artifacts/media"
    known={r["receipt"]:Path(r["video"]) for r in ledger["rows"] if r["kind"]=="evaluate"}
    older=assets/"references"
    for name,record in read(older/"manifest.json")["videos"].items():
        require(name==Path(record["path"]).name and record["result"] not in known,"reused video")
        known[record["result"]]=older/record["path"]
    movies=[]
    def add(file,info,run,mode,scene,expected=None,score="",strict="",receipt=""):
        require(info["sha256"]==sha(file) and info["codec_name"]=="h264" and info["pix_fmt"]=="yuv420p"
                and not info["black"] and info["flat_count"]==0 and info["decoded"]==int(info["nb_frames"])
                and (expected is None or info["decoded"]==expected), "video failed QC "+str(file))
        movies.append(dict(run=run,mode=mode,scene=scene,success=score,strict_all=strict,
                           local_video=str(file.relative_to(root)),result_sha256=receipt,
                           **{k:info[k] for k in ("width","height","avg_frame_rate","decoded","duration",
                                                "longest_near_still_s","sha256")}))
    for r in episodes:
        file=known.pop(r["receipt"])
        rec=read(file.with_suffix(".json"))
        require(rec["result"]==r["receipt"] and rec["scene"]==int(r["scene"]) and
                rec["job"]["mode"]==r["mode"] and rec["job"]["job_id"]==r["run"]
                and rec["video"]["avg_frame_rate"]=="60/1","mismatched reference video")
        add(file,rec["video"],r["run"],r["mode"],r["scene"],int(r["steps"])+1,
            r["success"],r["strict_all"],r["receipt"])
    require(not known and len(movies)==55,"missing or duplicate single-trial videos")
    combined=assets/"overview"
    for d in read(combined/"media.json")["videos"]:
        add(combined/d["name"],d["quality"],"synchronized","seven",8801)
    for name,qc in read(root/"a/sync/manifest.json")["videos"].items():
        add(root/"a/sync"/name,qc,"synchronized","S1",int(name[3:7]))
    add(vision/"vision_8801.mp4",read(vision/"movie.json")["qc"],"synchronized","vision",8801)
    require(len(movies)==64 and len({m["local_video"] for m in movies})==64,"expected nine comparisons")
    return movies


def generate(root,vision,out):
    outputs=root/"artifacts"
    verified=outputs/"verified"
    ledger=read(outputs/"receipts/complete/ledger.json")
    require(ledger["audit_sha256"]==sha(verified/"audit.json") and
            ledger["totals"]["complete_dev"]==25 and not ledger["pending"], "pending episodes")
    sizes,peers=derivations(root,verified)
    req=requests(root)
    episodes=records(verified/"episodes.csv")
    movies=references(root,episodes,ledger,vision)
    out.mkdir(exist_ok=False,parents=True)
    master=[]
    for x in records(outputs/"receipts/complete/ledger.csv"):
        for col in ("output_dir","video"):
            if x[col]:
                x[col]=str(Path(x[col]).relative_to(root))
        require(len(x["checkpoint_sha256"])==64,"missing training outcome")
        master.append(x)
    export(out/"jobs.csv",peers)
    export(out/"ledger.csv",master)
    export(out/"inference.csv",req)
    export(out/"movies.csv",movies)
    export(out/"methods.csv",records(verified/"methods.csv"))
    export(out/"episodes.csv",[{k:v for k,v in row.items() if not k.startswith("start_")} for row in episodes])
    export(out/"public_tasks.csv",records(outputs/"census/public_tasks.csv"))
    products=sorted(out.glob("*.csv"))
    write(out/"checks.json",dict(run_id=root.name,plan=ledger["plan_sha256"],counts=ledger["totals"],
        audits=ledger["audit_sha256"],source_files_verified=sizes,attempts=7,infrastructure_failures=0,
        verified_videos=len(movies),video_frames=sum(x["decoded"] for x in movies),
        hashes={k.name:sha(k) for k in products}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","vision","out"):
        p.add_argument("--"+k,type=Path,required=True)
    generate(**vars(p.parse_args()))
