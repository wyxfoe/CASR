"""Persist only completed work from this batch's isolated workspace. Verify every byte."""
from pathlib import Path
import argparse
import fcntl
import json
import time

from adaptive_plan import read, encoded, emit, sha, require, authorize, TM, UNI
from adaptive_dispatch import ledger
from adaptive_workspace import WorkingSet

EXPORT = r'''
from pathlib import Path
import json, os, sys, shutil, hashlib, subprocess
work,project,rel=map(Path,sys.argv[1:4])
model=work/rel
target=project/rel
stage=project/"control"/"export"/rel
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()
def check(path,expected):
    if any(digest(path/p)!=h for p,h in expected.items()):
        raise RuntimeError("persistence checksum failure")
def freeze(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

done=json.loads((model/"completed.json").read_bytes())
expected=done["sha256"].copy()
expected["completed.json"]=digest(model/"completed.json")
if not target.exists():
    if model.is_symlink():raise RuntimeError("dangling primary")
    if not shutil.disk_usage(project).free>100*2**30:raise RuntimeError("primary space")
    target.parent.mkdir(parents=True,exist_ok=True)
    stage.mkdir(parents=True,exist_ok=True)
    subprocess.run(["rsync","-rt","--checksum","--bwlimit=88000","--partial-dir=.partial",
                    str(model)+"/",str(stage)+"/"],check=True)
    check(stage,expected)
    for p in expected:freeze(stage/p)
    freeze(stage)
    if target.exists():raise RuntimeError("unexpected writer")
    stage.rename(target)
    freeze(target.parent)
check(target,expected)
if not model.is_symlink():
    # Replace only our temporary duplicate optimizer dump by a link to the durable copy.
    duplicate=model/"resume.pt"
    if not duplicate.is_symlink():
        if digest(duplicate)!=expected["resume.pt"]:raise RuntimeError("temporary dump changed")
        link=model/".resume_link"
        if not link.is_symlink():link.symlink_to(target/"resume.pt")
        if link.readlink()!=target/"resume.pt":raise RuntimeError("unexpected target")
        link.replace(duplicate)
print(json.dumps(dict(model=expected["model.pt"],receipt=expected["completed.json"],
    resume=expected["resume.pt"],files=len(expected),bytes=sum((target/p).stat().st_size for p in expected))))
'''


def retain(root,stop):
    h=WorkingSet(root)
    c=root/"control"
    dst=c/"persistent"
    dst.mkdir(exist_ok=True)
    while time.monotonic()<stop:
        accounted=0
        for completed in sorted((root/"train").glob("*/*/completed.json"),
                                key=lambda p:p.stat().st_mtime):
            rec=read(completed)
            t,m,s=rec["task"],rec["mode"],rec["seed"]
            name=f"{t}_{m}_s{s}"
            d=f"deploy_{name}.json"
            rel=f"train/{t}/{m}_s{s}"
            require(completed.parent==root/rel,"name")
            marker=dst/(name+".json")
            if not marker.exists():
                authorize(root,t,m,s)
                result=h.sh(f"python3 - {h.r} {h.real} {rel} <<'PY'\n{EXPORT}\nPY")
                data=json.loads(result)
                require(data["receipt"]==sha(completed) and data["model"]==rec["sha256"]["model.pt"],
                        "different receipt")
                emit(marker,encoded(data))
                ledger(root,"persistent_model",name=name,**data)
                print(time.strftime("%T"),"PERSISTED",name,data["bytes"],flush=True)
            if t in (TM,UNI):
                release=c/d
                if not release.exists():
                    continue
                proof=dst/d
                if not proof.exists():
                    require(read(release)["checkpoint_sha256"]==rec["sha256"]["model.pt"],"deployment mismatch")
                    h.sh(f"""cd {h.real}/control
if [[ ! -e {d} ]];then
 cp {h.r}/control/{d} export/.{d}
 echo "{sha(release)}  export/.{d}"|sha256sum -c -
 ln export/.{d} {d}
 unlink export/.{d}
fi
echo "{sha(release)}  {d}"|sha256sum -c -""")
                    emit(proof,encoded(dict(sha256=sha(release))))
            accounted+=1
        if accounted==90:
            return
        time.sleep(6)
    raise TimeoutError("check persistence queue")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    with (args.run/"control/persist.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        retain(args.run.resolve(),time.monotonic()+12*3600)
