"""Copy only sealed training evidence. Gate each FR3 quartet on numeric reproduction."""
from pathlib import Path
import argparse
import fcntl
import tempfile
import time
import numpy as np

from adaptive_audit.core import Evidence, read_plan
from adaptive_audit.training import conflicts, verify_training
from adaptive_dispatch import Node, ledger
from adaptive_fleet import done, inspect, order
from adaptive_plan import read, require, sha, encoded, FR3, TM, UNI, TASKS
from adaptive_release import release


def quartet(root,task):
    require(task in FR3,"expected a FR3 subtask")
    plan=read_plan(root)
    rows={}
    evidence=[]
    for mode in TASKS[task]:
        key=(task,mode,0)
        path=root/f"train/{task}/{mode}_s0"
        row,demos,activity=verify_training(Evidence(path),plan,key)
        require(row["local_order_hash"] and row["steps"]==8000 and sum(x["windows"] for x in demos)==row["val"],
                "incomplete validation grid")
        with np.load(path/"predictions.npz", allow_pickle=False) as arrays:
            # Recompute by trajectory in physical units. Pool before applying the root.
            ids=arrays["ids"][:,0]
            pred=arrays["pred"]
            target=arrays["target"]
            sums=np.zeros(8)
            for ep in np.unique(ids):
                i=np.flatnonzero(ids==ep)
                errors=pred[:,i].astype(np.float64)-target[None,i,:]
                sums+=np.sum(errors**2,axis=(0,1,2))
            n=len(ids)*4*16
            v=1000*np.sqrt(sums[:7].sum()/(n*7)),np.sqrt(sums[-1]/n)
            np.testing.assert_allclose(v,[row["joint_rmse_mrad"],row["gripper_rmse"]],atol=1e-10,rtol=1e-10)
        rows[key]=row
        evidence.append(dict(mode=mode,demos=len(demos),n=4*16*len(ids),steps=8000,
                      metrics=list(map(float,v)),stream_sha256=row["streams"],checkpoint_sha256=row["checkpoint_sha256"],
                      receipt_sha256=sha(path/"completed.json"),prediction_sha256=sha(path/"predictions.npz")))
    require(not conflicts(rows),"unmatched quartet")
    return dict(verified_by="offline.validate_ids + training.verify_training + episode sums",evidence=evidence)


def periodically(root,timeout,working=False):
    from adaptive_workspace import WorkingSet
    h=WorkingSet(root) if working else Node(root,"h200")
    c=root/"control"
    last=None
    started=time.monotonic()
    synced=set()
    for t,m,s in order():
        path=root/f"train/{t}/{m}_s{s}"
        if (path/"completed.json").exists():
            sealed=read(path/"completed.json")
            require(all(sha(path/k)==v for k,v in sealed["sha256"].items() if not k.endswith(".pt")),
                    "corrupt lightweight training evidence")
            synced.add((t,m,s))
    while time.monotonic()-started<timeout:
        rows,files,_=inspect(h)
        transfer=[]
        # Inference receipts are published only after successful native raw validation.
        for t in (TM,UNI):
            for m in TASKS[t]:
                for s in range(3):
                    rel=f"control/deploy_{t}_{m}_s{s}.json"
                    if rel in files and not (root/rel).exists():
                        transfer.append(rel)
        ready=[]
        for t,m,s in order():
            if (t,m,s) in synced or not done(rows,files,t,m,s):
                continue
            ready.append((t,m,s))
            transfer.append(f"train/{t}/{m}_s{s}/")
        if transfer:
            with tempfile.NamedTemporaryFile("w",dir=c/"tmp") as dl:
                dl.write("\n".join(transfer)+"\n")
                dl.flush()
                h.sync(str(root)+"/",h.r+"/",down=True,extra=["--files-from="+dl.name,"-r","--copy-links","--exclude=*.pt",
                        "--exclude=*.lock","--ignore-existing","--bwlimit=22000"])
            for t,m,s in ready:
                path=root/f"train/{t}/{m}_s{s}"
                sealed=read(path/"completed.json")
                require(all(sha(path/k)==v for k,v in sealed["sha256"].items() if not k.endswith(".pt")),
                        "receipt transfer mismatch")
                synced.add((t,m,s))
            ledger(root,"mirrored",keys=ready,paths=transfer)
        for task in FR3:
            rel=f"control/expand_{task}.json"
            if rel not in files and all((task,m,0) in synced for m in TASKS[task]):
                release(root,task,quartet(root,task),host=h)
        counts=(len(synced),len(list(c.glob("deploy_*.json"))))
        if counts!=last:
            print(time.strftime("%F %T"),counts,"+ ",ready,flush=True)
            last=counts
        if counts==(90,42):
            return
        time.sleep(15)
    raise TimeoutError("not all signed receipts are available")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--seconds",type=int,default=43200)
    p.add_argument("--working",action="store_true")
    a=p.parse_args()
    with (a.run/"control/mirror.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        periodically(a.run.resolve(),a.seconds,a.working)
