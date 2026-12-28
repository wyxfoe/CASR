"""Finite, ordered dispatch to one leased native renderer. No outcome-based retries."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import re
import shlex
import time

from adaptive_dispatch import Node, ledger
from adaptive_plan import authorize, emit, encoded, read, require, sha

TASKS={"T":"recog07","U":"univtac_grasp_classify"}
FIRST={"T":9000,"U":8801}


def jobs(root,platform):
    with (root/"control/rollout_plan.csv").open() as f:
        records=[row for row in csv.DictReader(f) if row["task"]==TASKS[platform]]
    keys=[(a["mode"],int(a["train_seed"]),int(a["scene_id"])) for a in records]
    require(len(records)==len(set(keys)) and keys[:2]==[("Full",0,FIRST[platform]),("D",0,FIRST[platform])],
            "ambiguous or reordered first pair")
    return keys


def dispatch_record(root,remote,platform,i,revision,attempt=1):
    task=TASKS[platform]
    records=jobs(root,platform)
    require(0<=i<len(records) and 1<=attempt<=3,"outside authorized plan")
    mode,seed,scene=records[i]
    row=authorize(root,task,mode,seed,scene)
    proof=read(root/"control"/f"deploy_{task}_{mode}_s{seed}.json")
    require(proof["valid"] and proof["rows"] and all(a["valid"] and a["exact_singleton"] for a in proof["rows"])
            and (proof["task"],proof["mode"],proof["seed"])==(task,mode,seed)
            and re.fullmatch("[0-9a-f]{64}",proof["checkpoint_sha256"])
            and revision==proof["revision"],"not cleared for deployment")
    if i>=2:
        cleared=read(root/"control"/f"expand_{task}.json")
        require(cleared["task"]==task and cleared["engineering_accepted"] and
                sha(root/"control/protocol.json")==cleared["protocol_sha256"],"missing release")
    return dict(task=task,mode=mode,seed=seed,scene=scene,run_id=root.name,attempt=attempt,
                out=f"{remote}/rollout/{task}/{mode}_s{seed}/{scene}",config_hash=row["config_hash"],
                checkpoint_sha256=proof["checkpoint_sha256"],revision=revision)


def dispatch(root,queue,index,attempt=1,revision=None):
    require(re.fullmatch("[TU][0-9]{2,3}",queue),"bad queue")
    c=root/"control"
    if revision is None:
        revision=(c/"inputs/deploy.sha").read_text().strip()
    node=Node(root,"l20")
    q=f"{node.r}/queue_{queue}"
    grant=dispatch_record(root,node.r,queue[0],index,revision,attempt)
    name=f"{queue[0]}_{index:03d}"
    assignment=c/"grants"/f"{name}_{attempt}.json"
    assignment.parent.mkdir(exist_ok=True)
    with (c/"renderer.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        require(not assignment.exists() and not (c/"receipts"/(name+".json")).exists(),"claimed key")
        if index:
            require((c/"receipts"/f"{queue[0]}_{index-1:03d}.json").is_file(),"previous key unsealed")
        if attempt>1:
            prior=read(c/"infra"/f"{name}_{attempt-1}.json")
            require(prior["no_official_outcome"] and prior["archive"] and prior["cause"],"unreconciled retry")
        emit(assignment,encoded(grant))
        ledger(root,"grant",queue=queue,index=index,job=grant,sha256=sha(assignment))
        text=json.dumps(grant,separators=(",",":"),allow_nan=False)
        node.sh(f"""cd {q}
! test -d {grant['out']} || exit 77
for tok in STOP done.json ready.json active.json;do if [[ -e "$tok" ]];then exit 78;fi;done
p=$(mktemp .case.XXXXXX)
printf '%s\\n' {shlex.quote(text)} >"$p"
ln "$p" ready.json
rm "$p"
""")
        ledger(root,"issued",queue=queue,index=index,job=grant)
        print("ISSUED",queue,index,grant["task"],grant["mode"],grant["seed"],grant["scene"],flush=True)
    return grant


def collect(root,queue,index,attempt=1):
    """Retire only the matching acknowledged job. Keep the original remote and local receipts."""
    require(re.fullmatch("[TU][0-9]{2,3}",queue),"bad queue")
    node=Node(root,"l20")
    q=f"{node.r}/queue_{queue}"
    name=f"{queue[0]}_{index:03d}"
    c=root/"control"
    grant=read(c/"grants"/f"{name}_{attempt}.json")
    with (c/"renderer.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        dst=c/"receipts"/(name+".json")
        status=node.sh(f"""cd {q}
if [[ ! -f done.json ]];then echo pending
elif [[ -f active.json ]] && ! grep -qE '"ok" *: *false' done.json;then echo pending
else cat done.json;fi""").strip()
        if status=="pending":
            return None
        data=json.loads(status)
        require(data.get("ok",True),repr(data))
        for k in ("task","mode","seed","scene","revision","checkpoint_sha256","out"):
            require(data[k]==grant[k],"mismatched receipt "+k)
        require(type(data["success"]) is bool and data["steps"]>0,"missing outcome")
        if queue[0]=="T":
            require(data["official_valid"] and data["archive_complete"],"missing official record")
        emit(dst,encoded(data))
        node.sh(f"""cd {q}
test ! -e active.json && test ! -e {name}.json && test -f {grant["out"]}/completed.json || exit 70
mv done.json {name}.json""")
        ledger(root,"native_complete",queue=queue,index=index,job=grant,success=data["success"],
               steps=data["steps"],receipt_sha256=sha(dst))
        print("SEALED",queue,index,data["mode"],data["seed"],data["scene"],data["steps"],data["success"],flush=True)
        return data


def drive(root,queue,start,stop,shutdown=False):
    """A bounded queue. The renderer and its inference worker cannot invent cases."""
    platform=queue[0]
    require(0<=start<stop<=len(jobs(root,platform)),"invalid slice")
    c=root/"control"
    node=Node(root,"l20")
    with (c/("drive_"+platform+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in range(start,stop):
            name=f"{platform}_{i:03d}"
            dst=c/"receipts"/(name+".json")
            if dst.exists():
                data=read(dst)
                require((data["mode"],data["seed"],data["scene"])==jobs(root,platform)[i],"bad receipt")
                continue
            assigned=sorted((c/"grants").glob(name+"_*.json"))
            attempt=len(assigned) or 1
            if not assigned:
                dispatch(root,queue,i)
            started=time.monotonic()
            while collect(root,queue,i,attempt) is None:
                seconds=time.monotonic()-started
                if seconds>900:
                    raise TimeoutError(f"inspect outstanding native case {name}, never re-issue blindly")
                time.sleep(2 if seconds<150 else 5)
        if shutdown:
            node.sh(f"cd {node.r}/queue_{queue}; test ! -f active.json && test ! -f ready.json && test ! -f done.json && touch STOP")
            ledger(root,"renderer_stop",queue=queue,last=stop-1)


def await_slice(root,queue,start,stop,seconds=1800):
    """Wait for each of the *preordered* releases, without reordering by availability."""
    platform=queue[0]
    schedule=jobs(root,platform)
    require(0<=start<stop<=len(schedule),"invalid release slice")
    for i in range(start,stop):
        mode,seed,scene=schedule[i]
        deploy=f"deploy_{TASKS[platform]}_{mode}_s{seed}.json"
        before=time.monotonic()
        while not (root/"control/persistent"/deploy).is_file():
            if time.monotonic()-before>seconds:
                raise TimeoutError("deployment receipt "+deploy)
            time.sleep(3)
        require(read(root/"control/persistent"/deploy)["sha256"]==sha(root/"control"/deploy),"changed release")
        drive(root,queue,i,i+1)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--queue",required=True)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--attempt",type=int,default=1)
    p.add_argument("--stop",type=int,help="exclusive end for the single-renderer controller")
    p.add_argument("--shutdown",action="store_true")
    p.add_argument("--await-release",action="store_true")
    args=p.parse_args()
    if args.await_release:
        if args.stop is None or args.shutdown:
            p.error("awaited ranges require --stop and separate shutdown")
        await_slice(args.run.resolve(),args.queue,args.index,args.stop)
    elif args.stop is None:
        dispatch(args.run.resolve(),args.queue,args.index,args.attempt)
    else:
        drive(args.run.resolve(),args.queue,args.index,args.stop,args.shutdown)
