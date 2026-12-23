"""Run a finite group of fresh policy-only simulations and preserve raw commands."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from casr_stdio import joined
from collect_openvitac_native import TASKS

ROOT = Path(__file__).resolve().parents[1]


def machine(args,which):
    host,control,base = getattr(args,which)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9@_.-]*",host) or not re.fullmatch(r"/[a-zA-Z0-9/_%.~-]+",control):
        raise ValueError("invalid remote login or control path")
    pattern = r"/data/wyx/[a-zA-Z0-9_]+" if which=="h200" else r"/home/[a-z0-9_]+/casr_[a-z0-9_]+"
    if not re.fullmatch(pattern,base):
        raise ValueError("invalid remote root")
    ssh = ["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15",
           "-o","ServerAliveInterval=45","-S",control]
    copy = ["rsync","-rt","--mkpath","--ignore-existing","--partial-dir=.rsync-partial","--timeout=500",
            "-e",shlex.join(ssh)]
    return [*ssh,host],copy,host,base


def deploy(args,side,rev):
    ssh,copy,host,base = machine(args,side)
    path = args.root/"native01"/f"live_{rev}.tar"
    if not path.exists():
        subprocess.run(["git","archive","--format=tar",f"--output={path}",rev,"scripts","tacloop"],
                       cwd=ROOT,check=True)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    subprocess.run([*copy,str(path),f"{host}:{base}/sources/"],check=True)
    folder = "native_runtime/"+rev
    body = f"""set -eu
umask 077
cd {base}
echo "{sha}  sources/{path.name}" | sha256sum -c -
if ! test -f {folder}/ready; then
    mkdir -p {folder}
    tar -xf sources/{path.name} -C {folder}
    ln -s "$PWD/extras/roboverse_learn" {folder}/roboverse_learn
    ln -s "$PWD/extras/runs" {folder}/runs
    touch {folder}/ready
fi"""
    subprocess.run([*ssh,body],check=True)
    return Path(base),folder+"/scripts/openvitac_native_peer.sh",ssh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--family",choices=("fm","pi","rgb"),required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--ipc-wait",action="store_true",help="allow a 1 s sensor IPC deadline for local Hardness")
    p.add_argument("--l20",nargs=3,metavar=("HOST","CONTROL","DIR"))
    p.add_argument("--h200",nargs=3,metavar=("HOST","CONTROL","DIR"))
    p.add_argument("--accept-nvidia-eula",action="store_true",required=True)
    args = p.parse_args()
    if args.ipc_wait and (args.task!="hardness_classification" or args.l20):
        p.error("the IPC recovery is scoped to local Hardness")
    args.root = args.root.resolve()
    if not all(re.fullmatch(r"[a-z0-9_]+",s) for s in (args.group,args.name)):
        p.error("invalid run directory")
    if (args.family=="rgb")!=args.group.startswith("rgbnative"):
        p.error("group and family must agree")
    if args.family in ("pi","rgb") and not args.h200:
        p.error("external models must use their original H200 worker")
    rev = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    subprocess.run(["git","diff","--exit-code","HEAD","--","scripts/eval_openvitac_native.py",
                    "scripts/openvitac_native_worker.py","scripts/openvitac_native_peer.sh"],cwd=ROOT,check=True)
    def peer(role,side):
        loc = (args.root,ROOT/"scripts/openvitac_native_peer.sh",[]) if side=="local" else deploy(args,side,rev)
        base,script,ssh = loc
        cmd = ["bash",str(script),role,side,args.task,args.group,args.family,args.name]
        if role=="sim":
            cmd.append("--accept-nvidia-eula")
        text = f"exec 3<&0 4>&1 1>&2; cd {shlex.quote(str(base))} && exec {shlex.join(cmd)}"
        if role=="sim":
            text = f"export CASR_OV_WAIT={int(args.ipc_wait)}; " + text
        return [*ssh,text] if ssh else ["bash","-c",text]
    model = peer("model","h200" if args.h200 else "local")
    sim = peer("sim","l20" if args.l20 else "local")
    path = Path("native01")/args.name/args.task/args.group
    local = args.root/path
    n = {"fm":16, "pi":4, "rgb":8}[args.family]
    if args.l20:
        _,copy,host,base = machine(args,"l20")
    for i in range(n):
        if (local/"complete.json").exists():
            print("VERIFIED COMPLETION FILE",local,flush=True)
            break
        print("RUN",args.task,args.group,i+1,flush=True)
        if args.ipc_wait:
            # Kit can exit without running Python finally blocks. The supervisor
            # records the selected IPC policy and all published rows separately.
            def rows():
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in local.glob("[0-9]*_*.json")}
            original = rows()
            begin = time.time_ns()
            ok = False
            try:
                joined(model,sim)
                ok = True
            finally:
                local.mkdir(exist_ok=True,parents=True)
                current = rows()
                published = {k:v for k,v in current.items() if k not in original}
                data = dict(revision=rev,group=args.group,task=args.task,family=args.family,
                            wait_ms=1000,original_ms=20,start_ns=begin,end_ns=time.time_ns(),
                            process_ok=ok,published=published,
                            source={k:hashlib.sha256((ROOT/"scripts"/k).read_bytes()).hexdigest()
                                    for k in ("openvitac_ipc.py","openvitac_native_peer.sh",
                                              "run_openvitac_native.py","eval_openvitac_native.py")})
                with (local/f"transport_{begin}.json").open("x") as f:
                    json.dump(data,f,indent=2)
                if not original.items() <= current.items():
                    raise RuntimeError("previously recorded trials changed")
        else:
            joined(model,sim)
        if args.l20:
            subprocess.run([*copy,f"{host}:{base}/{path}/",str(local)+"/"],check=True)
    if not (local/"complete.json").is_file():
        raise RuntimeError("missing official trials")


if __name__=="__main__":
    main()
