"""Single-writer ledger and host-scoped, checksummed source snapshots.

Private host specs are local files outside git. Commands are argument lists,
not interpolated remote shell fragments. One invocation never resubmits a key.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time

from adaptive_plan import read, require, sha, emit, encoded


def ledger(run, event, **data):
    c=Path(run)/"control"
    with (c/"ledger.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (c/"ledger.jsonl").open("a") as f:
            f.write(json.dumps(dict(run_id=Path(run).name,ts=time.time(),event=event,**data),
                               ensure_ascii=False,allow_nan=False,sort_keys=True)+"\n")
            f.flush()
            os.fsync(f.fileno())


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd,check=True,text=True,stdout=subprocess.PIPE,**kwargs).stdout


class Node:
    def __init__(self, root, host):
        self.local=Path(root).resolve()
        self.host=host
        self.cfg=read(self.local/"control/hosts.json")[host]
        self.r=self.cfg["run"]
        self.base=self.cfg["base"]
        require(Path(self.r).name==self.local.name and
                all(re.fullmatch(r"/[A-Za-z0-9_./-]+",p) and ".." not in p for p in (self.r,self.base)),
                "unexpected run or base path")

    def sh(self,script):
        return run_cmd([*self.cfg["conn"],self.cfg["target"],"bash -s"],
                       input="set -eo pipefail\numask 077\n"+script+"\n")

    def sync(self, local, remote, *, down=False, extra=()):
        require(str(remote).startswith(self.r+"/") and ".." not in Path(remote).parts,"unsafe remote")
        args=[str(local),self.cfg["target"]+":"+str(remote)]
        if down:
            args.reverse()
        return run_cmd(["rsync","-rtp","--checksum","--mkpath","--partial-dir=.partial",
                        "--timeout=600","-e",shlex.join(self.cfg["conn"]),*extra,*args])

    def info(self):
        return self.sh("nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used --format=csv,noheader")

    def stage(self,src):
        src=Path(src).resolve()
        rev=run_cmd(["git","rev-parse","HEAD"],cwd=src).strip()
        require(not run_cmd(["git","status","--porcelain","--","scripts","tacloop"],cwd=src),"dirty source")
        local=self.local/"control/packages"/rev
        local.parent.mkdir(exist_ok=True)
        if not local.exists():
            with tempfile.TemporaryDirectory(dir=local.parent) as tmp:
                stage=Path(tmp)/"src"
                stage.mkdir()
                arc=Path(tmp)/"pack.tar"
                run_cmd(["git","archive","--format=tar","-o",str(arc),rev,"scripts","tacloop"],cwd=src)
                run_cmd(["tar","-xf",str(arc),"-C",str(stage)])
                lines=[sha(p)+"  "+str(p.relative_to(stage))+"\n"
                       for p in sorted(stage.rglob("*")) if p.is_file()]
                original=src.parent/"tac-loop/latent-A2A/roboverse_learn"
                for suffix in ("il/utils/models/flow_net.py","il/utils/models/layers.py",
                               "il/policies/dp/models/diffusion/positional_embedding.py"):
                    lines.append(sha(original/suffix)+"  roboverse_learn/"+suffix+"\n")
                (stage/"source.sha256").write_text("".join(lines))
                stage.rename(local)
        package=sha(local/"source.sha256")
        r=self.r
        dest=r+"/src/"+rev
        status=self.sh(f"mkdir -p {r}/{{control/{{leases,logs,requests}},train,cache,src,rollout,analysis,tmp}}; "
                       f"if [ -d {dest} ];then echo ready;else echo new;fi").strip()
        if status=="new":
            staging=dest+".stage"
            self.sync(str(local)+"/",staging+"/")
            self.sh(f"""cd {staging}
ln -sfn {self.base}/extras/roboverse_learn roboverse_learn
ln -sfn {self.base}/extras/runs runs
echo "{package}  source.sha256" | sha256sum -c -
sha256sum --quiet -c source.sha256
test ! -e {dest}
mv -T {staging} {dest}
""")
        else:
            self.sh(f'cd {dest}; echo "{package}  source.sha256" | sha256sum -c -; sha256sum --quiet -c source.sha256')
        for file in ("scenes.json","train_plan.csv","rollout_plan.csv","protocol.json","frozen.json"):
            target=r+"/control/"+file
            local_file=self.local/"control"/file
            if self.sh(f"test -e {target} && echo ok || echo new").strip()=="new":
                self.sync(local_file,target,extra=("--ignore-existing",))
            self.sh(f'echo "{sha(local_file)}  {target}"|sha256sum -c -')
        ledger(self.local,"verified_package",host=self.host,revision=rev,package=package)
        return rev

    def submit(self, rev, key, gpu, argv, **meta):
        require(re.fullmatch(r"[0-9a-f]{40}",rev) and re.fullmatch(r"[a-zA-Z0-9_-]+",key),"invalid key")
        r=self.r
        h=self.base
        c=r+"/src/"+rev
        package=sha(self.local/"control/packages"/rev/"source.sha256")
        dev="cpu"
        if str(gpu)!="cpu":
            lines=self.info().splitlines()
            device=next(row.split(", ") for row in lines if row.split(",")[0]==str(gpu))
            require(int(device[4].split()[0])<1000,"occupied GPU")
            dev=device[1]
        expanded=[str(v).replace("{R}",r).replace("{H}",h).replace("{C}",c) for v in argv]
        request=dict(host=self.host,key=key,revision=rev,package=package,device=dev,args=argv,**meta)
        path=self.local/"control/receipts"/(key+".json")
        with path.open("xb") as f:
            f.write(encoded(request))
        ledger(self.local,"claimed",**request)
        cmd=shlex.join(["bash","scripts/adaptive_lease.sh",key,dev,*expanded])
        try:
            response=self.sh(f"""cd {c}
d={r}/control
mkdir "$d/requests/{key}"
export CASR_RUN={r} CASR_BASE={h} CASR_GIT_REVISION={rev} CASR_PACKAGE_SHA256={package}
setsid {cmd} > "$d/logs/{key}.log" 2>&1 </dev/null &
echo $! > "$d/requests/{key}/launcher"
echo $!
""").strip()
        except Exception:
            ledger(self.local,"claim_requires_review",host=self.host,key=key)
            raise
        ledger(self.local,"submitted",host=self.host,key=key,launcher=response)
        return key,response

    def status(self):
        return self.sh(f"""cd {self.r}/control; for p in requests/*;do
[ -d "$p" ] || continue
k=${{p##*/}}
d=leases/$k
pid=$(cat "$d/pid" 2>/dev/null || cat "$p/launcher" 2>/dev/null || echo 0)
if [ -f "$d/exitcode" ];then state=exit:$(cat "$d/exitcode")
elif [ "$pid" -gt 0 ] && kill -0 "$pid" 2>/dev/null;then state=running
else state=review;fi
echo "$k $pid $state" "$(tail -1 "logs/$k.log"|cut -c1-175)"
done""")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--host",required=True)
    sub=p.add_subparsers(dest="op",required=True)
    sub.add_parser("stage").add_argument("--src",type=Path,default=Path.cwd())
    sub.add_parser("status")
    s=sub.add_parser("submit")
    for name in ("rev","key","gpu"):
        s.add_argument(name)
    s.add_argument("cmd",nargs="+")
    a=p.parse_args()
    node=Node(a.run,a.host)
    if a.op=="stage":
        print(node.stage(a.src))
    elif a.op=="submit":
        print(node.submit(a.rev,a.key,a.gpu,a.cmd))
    else:
        print(node.status())


if __name__=="__main__":
    main()
