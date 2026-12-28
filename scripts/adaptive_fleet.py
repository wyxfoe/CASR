"""Finite master-side scheduler for the signed, gated development grid.

Run from the controller, do not schedule any simulator. Reconcile remote leases
and receipts on every pass. Unacknowledged requests are never blindly repeated.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import time

from adaptive_dispatch import Node
from adaptive_plan import FR3, TM, UNI, TASKS, authorize, require, read, sha

# Issue in the order the single resident simulator will need these weights.
UORDER=("D","V","NF","Full")
TORDER=("D","DPX","Full","V","SS","SD","IS","NF","NH","POS")
FORDER=("draw","dispense","gauze","cap")


def order():
    return ([(TM,m,0) for m in TORDER]+[(UNI,m,0) for m in UORDER]+
            [(TM,m,1) for m in ("V","SS","SD","IS","NF","NH","POS","Full","D","DPX")]+
            [(UNI,m,s) for s in (1,2) for m in UORDER]+
            [(TM,m,2) for m in ("IS","NF","NH","POS","Full","D","DPX","V","SS","SD")]+
            [(t,m,s) for s in (0,1,2) for t in FORDER for m in TASKS[t]])


def inspect(node):
    code=r'''
import json,os,pathlib,subprocess
from pathlib import Path
jobs={}
def get(p,missing=""):
    try:return p.read_text().strip()
    except FileNotFoundError:return missing
for x in Path("control/requests").iterdir():
    d=Path("control/leases")/x.name
    pid=int(get(d/"pid") or get(x/"launcher") or 0)
    rc=get(d/"exitcode")
    status=("exit:"+rc if rc else ("running" if pid and Path(f"/proc/{pid}").exists() else "review"))
    jobs[x.name]=[status,get(d/"identity").split(" ")[-1],pid]
files=[str(q) for g in ("control/preflight_*.json","control/expand_*.json","control/deploy_*.json",
            "train/*/*/completed.json","cache/*/complete.json") for q in Path().glob(g)]
print(json.dumps([jobs,files]))
'''
    rows,files=json.loads(node.sh(f"cd {node.r}\npython3 - <<'PY'\n{code}\nPY"))
    busy={device for status,device,_ in rows.values() if status=="running"}
    free=[]
    for line in node.info().splitlines():
        k,uuid,name,util,mem=line.split(", ")
        if uuid not in busy and int(mem.split()[0])<1000 and int(util.split()[0])<10:
            free.append(int(k))
    return rows,set(files),free


def submitted(root,key):
    return (root/"control/receipts"/(key+".json")).exists()


def success(rows,key):
    return key in rows and rows[key][0]=="exit:0"


def tr(t,m,s):
    return f"tr_{t}_{m}_s{s}_01"


def done(rows,files,t,m,s):
    return success(rows,tr(t,m,s)) and f"train/{t}/{m}_s{s}/completed.json" in files


def available(root,rows,files,allowed):
    tasks=[]
    # All six independent shards cover all tasks.
    reduced=all(success(rows,f"fr3cache_{k}_01") for k in range(6))
    if reduced and not submitted(root,"fr3reduce_01") and any(t in allowed for t in FR3):
        tasks.append(("fr3_cache","fr3reduce_01","cpu",
                      ["python","-u","scripts/adaptive_fr3_cache.py","reduce","--cache","{R}/cache"],{}))
    for t in FORDER:
        key=f"check_{t}_01"
        if (t in allowed and success(rows,"fr3reduce_01") and f"cache/{t}/complete.json" in files
                and f"control/preflight_{t}.json" not in files and not submitted(root,key)):
            tasks.append(("check",key,"gpu",["python","-u","scripts/adaptive_check.py","--task",t,
                          "--cache","{R}/cache","--device","cuda:0","--out",f"{{R}}/control/preflight_{t}.json"],{}))
    for t in (UNI,TM):
        if t not in allowed:
            continue
        for s in (1,2):
            # U1 may open before the entire quartet has finished training.
            groups=[[m] for m in (UORDER if t==UNI else TORDER)]
            for group in groups:
                if not all(done(rows,files,t,m,s) for m in group):
                    continue
                modes=[m for m in group if f"control/deploy_{t}_{m}_s{s}.json" not in files]
                if not modes:
                    continue
                key=f"verify_{t}_s{s}_"+(group[0] if len(group)==1 else "cohort")+"_01"
                if not submitted(root,key):
                    tasks.append(("deploy",key,"gpu",["python","-u","scripts/adaptive_infer.py","--run","{R}",
                                  "--task",t,"--seed",str(s),"--check",*modes],{}))
    for t,m,s in order():
        key=tr(t,m,s)
        if (t not in allowed or submitted(root,key) or key in rows or
            f"train/{t}/{m}_s{s}/completed.json" in files or f"control/preflight_{t}.json" not in files or
            (s and f"control/expand_{t}.json" not in files)):
            continue
        if s:
            proof=read(root/f"control/expand_{t}.json")
            require(proof["task"]==t and proof["engineering_accepted"] and
                    proof["protocol_sha256"]==sha(root/"control/protocol.json"),"expansion not signed")
        plan=authorize(root,t,m,s)
        tasks.append(("train",key,"gpu",["python","-u","scripts/adaptive_train.py","--run","{R}","--task",t,
                      "--mode",m,"--seed",str(s)],dict(plan=plan)))
    return tasks


def run(root,gpus,allowed,working=False):
    with (root/"control/train_plan.csv").open() as f:
        grid={(r["task"],r["mode"],int(r["train_seed"])) for r in csv.DictReader(f)}
    require(len(order())==90 and grid==set(order()),"grid mismatch")
    require(set(gpus)<=set(range(8)) and len(gpus)==len(set(gpus)),"GPU pool")
    from adaptive_workspace import WorkingSet
    h=WorkingSet(root) if working else Node(root,"h200")
    last=None
    while True:
        rows,files,free=inspect(h)
        free=[g for g in gpus if g in free]
        remaining=[a for a in order() if a[0] in allowed and not done(rows,files,*a)]
        pending=[(t,m,s) for t in (UNI,TM) if t in allowed for m in TASKS[t] for s in range(3)
                 if f"control/deploy_{t}_{m}_s{s}.json" not in files]
        running=[k for k,r in rows.items() if r[0]=="running"]
        bad={k:r[0] for k,r in rows.items() if k.startswith(("fr3cache_","tr_","check_","verify_","fr3reduce_"))
             and r[0] not in ("running","exit:0")}
        stamp=(len(remaining),len(pending),sorted(running),bad)
        if last!=stamp:
            print(time.strftime("%F %T"),"remaining / deployment checks",*stamp,flush=True)
            last=stamp
        if not (remaining or pending):
            print("VERIFIED GRID",sorted(allowed),flush=True)
            return
        candidates=available(root,rows,files,allowed)
        for name,key,device,args,extra in candidates:
            if device!="cpu" and not free:
                continue
            g=free.pop(0) if device=="gpu" else "cpu"
            rev=(root/f"control/inputs/{name}.sha").read_text().strip()
            print(time.strftime("%F %T"),g,h.submit(rev,key,g,args,**extra),flush=True)
        if bad and not candidates and not any(k.startswith(("tr_","check_","verify_","fr3")) for k in running):
            raise RuntimeError("review interrupted jobs "+str(bad))
        time.sleep(6 if free else 12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    p.add_argument("--tasks",nargs="+",choices=list(TASKS),default=list(TASKS))
    p.add_argument("--working",action="store_true")
    a=p.parse_args()
    root=a.run.resolve()
    with (root/"control/fleet.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root,a.gpus,set(a.tasks),a.working)
