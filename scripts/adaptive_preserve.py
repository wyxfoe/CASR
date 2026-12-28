"""Pipeline for immutable frame evidence, independent CPU scores and lossless migration.

After the transfer, full extraction with SHA checks and remote readback, large
buffers may leave the renderer scratch disk. Original native directory structure
and bytes are retained in the tar.zst. All light evidence and MP4s remain local.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from adaptive_dispatch import ledger, Node
from adaptive_plan import read, emit, encoded, require, sha, authorize
from adaptive_release import video_check
from adaptive_rollouts import TASKS, jobs


def verify_tar(path, expected):
    seen=set()
    proc=subprocess.Popen(["zstd","-q","-dc",str(path)],stdout=subprocess.PIPE)
    with proc:
        with tarfile.open(mode="r|",fileobj=proc.stdout) as arc:
            for obj in arc:
                name=obj.name.removeprefix("./")
                if obj.isdir():
                    continue
                require(name not in seen and obj.isfile() and name in expected,"unexpected member "+name)
                h=hashlib.sha256()
                with arc.extractfile(obj) as f:
                    for block in iter(lambda: f.read(1<<20),b""):
                        h.update(block)
                require(h.hexdigest()==expected[name],"archive member checksum "+name)
                seen.add(name)
        while proc.stdout.read(1<<20):
            pass
    require(not proc.returncode and seen==set(expected),"archive incomplete")


def archive(folder,dest,expected):
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as part:
            tmp=Path(part)/dest.name
            source=subprocess.Popen(["tar","-C",str(folder),"--sort=name","--mtime=@0","--owner=0",
                                     "--group=0","--numeric-owner","-cf","-","."],stdout=subprocess.PIPE)
            with source:
                subprocess.run(["zstd","-3","-T2","-q","-o",str(tmp)],stdin=source.stdout,check=True)
            require(source.returncode==0,"tar failed")
            os.link(tmp,dest)
    verify_tar(dest,expected)
    return sha(dest)


def validate_native(folder,media,key,completed):
    filename=media/"score.json"
    clip=media/"video.mp4"
    result=read(filename)
    if key=="T":
        require(result["receipt_sha256"]==sha(folder/"completed.json") and result["official_valid"] and
                result["video"]["sha256"]==sha(clip), "T evidence mismatch")
        row=result["episode"]
    else:
        require(result["completed_sha256"]==sha(folder/"completed.json") and result["video_sha256"]==sha(clip),
                "U evidence mismatch")
        row=result
    fields=("task","mode","seed","scene","revision","checkpoint_sha256","success","steps","reason")
    require(all(row[k]==completed[k] for k in fields),"score identity")
    return dict(score_sha256=sha(filename),
                video=video_check(clip,completed["steps"]+1,20 if key=="T" else 60))


def derive(folder,media,key):
    if (media/"score.json").is_file():
        return
    require(not media.exists(),"partial evidence, reconcile before deriving again")
    media.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=media.parent) as tmp:
        product=Path(tmp)/"media"
        product.mkdir()
        score,video=product/"score.json",product/"video.mp4"
        here=Path(__file__).resolve().parent
        if key=="T":
            args=["adaptive_tac_score.py","--out",folder,"--score",score,"--video",video,"--visibility"]
            with (product/"score.log").open("xb") as f:
                subprocess.run([sys.executable,here/args[0],*args[1:]],check=True,stdout=f)
        else:
            with score.open("xb") as f:
                subprocess.run([sys.executable,here/"adaptive_lab_score.py","--episode",folder,"--video",video],
                               check=True,stdout=f)
            fields=read(score)
            fields["video"]=str(media/"video.mp4")
            score.write_bytes(encoded(fields))
        product.rename(media)


def migrate(root,platform,i,host,release_scratch):
    node=Node(root,"l20")
    storage=Node(root,host)
    name=f"{platform}_{i:03d}"
    c=root/"control"
    receipt=c/"receipts"/(name+".json")
    marker=c/"media"/(name+".json")
    marker.parent.mkdir(exist_ok=True)
    if marker.exists():
        return read(marker)
    seen=read(receipt)
    mode,seed,scene=jobs(root,platform)[i]
    task=TASKS[platform]
    authorize(root,task,mode,seed,scene)
    rel=f"{task}/{mode}_s{seed}/{scene}"
    src=node.r+"/rollout/"+rel
    require(seen["out"]==src,"render path mismatch")
    folder=root/"rollout"/rel
    media=root/"media"/rel
    tmp=root/"staging"/(name+".tar.zst")
    require(shutil.disk_usage(root).free>6*1024**3,"local staging space")
    start=time.time()
    if not (folder/"completed.json").exists() or any(not (folder/k).is_file()
            for k in seen.get("sha256",seen.get("hashes",{}))):
        node.sync(str(folder)+"/",src+"/",down=True,extra=["--bwlimit=32000","--ignore-existing"])
    done=read(folder/"completed.json")
    require(all(seen[k]==done[k] for k in done),"receipt mismatch")
    expected=dict(done["sha256" if platform=="T" else "hashes"])
    expected["completed.json"]=sha(folder/"completed.json")
    for path in expected:
        require(re.fullmatch(r"[a-zA-Z0-9./_-]+",path) and ".." not in path and not path.startswith("/"),
                "unsafe name")
    require(set(expected)=={str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()},
            "unexpected files in raw archive")
    downloaded=time.time()
    derive(folder,media,platform)
    checks=validate_native(folder,media,platform,done)
    scored=time.time()
    digest=archive(folder,tmp,expected)
    compressed=time.time()
    dest=storage.r+"/evidence/"+rel+".tar.zst"
    storage.sh(f"""mkdir -p {Path(dest).parent}
test $(df -B1 --output=avail {storage.r} |tail -1) -gt $((75*1024*1024*1024))""")
    storage.sync(tmp,dest,extra=["--bwlimit=26000","--ignore-existing"])
    storage.sh(f'echo "{digest}  {dest}"|sha256sum -c -')
    stamp=dict(name=name,logical_path=rel,storage=host,archive=f"evidence/{rel}.tar.zst",
               archive_sha256=digest,bytes=tmp.stat().st_size,source_bytes=sum((folder/p).stat().st_size
               for p in expected),member_count=len(expected),receipt_sha256=expected["completed.json"],
               download_s=downloaded-start,score_s=scored-downloaded,compressed_s=compressed-scored,
               upload_s=time.time()-compressed,**checks)
    emit(marker,encoded(stamp))
    ledger(root,"archived",**stamp)
    # Thin only the duplicate scratch copies, never any file of a prior run.
    # Keep first-pair evidence intact on all three hosts.
    if i>=2 and release_scratch:
        raw=[k for k in expected if (k.startswith("raw/") and k.endswith(".rgb")) or k=="rgb.zip"]
        require(len(raw)==(4 if platform=="T" else 1),"large buffer manifest")
        require(re.fullmatch(r"/[a-zA-Z0-9./_-]+",src) and src.startswith(node.r+"/rollout/"),"scope")
        cmd=f"cd {src}\n"
        for k in raw:
            cmd+=f'echo "{expected[k]}  {k}"|sha256sum -c -\n'
        cmd+="unlink "+("\nunlink ".join(raw))
        node.sh(cmd)
        for k in raw:
            require(sha(folder/k)==expected[k],"staging mismatch")
            (folder/k).unlink()
        ledger(root,"scratch_migrated",name=name,sha256=digest,files=raw,storage=host)
    tmp.unlink()
    print("ARCHIVED",name,rel,round(stamp["bytes"]/1e6),round(time.time()-start,1),flush=True)
    return stamp


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--platform",choices=list(TASKS),required=True)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,required=True)
    p.add_argument("--storage",choices=["h20","h200"],default="h20")
    p.add_argument("--migrate-scratch",action="store_true")
    p.add_argument("--pending-limit",type=int,default=1200)
    a=p.parse_args()
    r=a.run.resolve()
    require(0<=a.start<a.stop<=len(jobs(r,a.platform)),"unplanned range")
    with (r/"control"/("media_"+a.platform+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in range(a.start,a.stop):
            wait=time.monotonic()
            while not (r/f"control/receipts/{a.platform}_{i:03d}.json").is_file():
                if time.monotonic()-wait>a.pending_limit:
                    raise TimeoutError("reconcile unfinished case before resuming")
                time.sleep(3)
            migrate(r,a.platform,i,a.storage,a.migrate_scratch)
