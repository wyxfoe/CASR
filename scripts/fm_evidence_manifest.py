"""Read-only validation of historical jobs, including re-used and rejected launcher receipts."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

from fm_boundary_audit import U, BASE, FM, TASK, js, git, checksum, save_json, table, validate
from report_univtac import verify_termination
from univtac_data import DATA, REV, protocol
from train_univtac import fingerprints, policy_spec


def hash_map(folder,receipt):
    for k,h in receipt.items():
        validate(checksum(folder/k)==h,"failed digest "+str(folder/k))


def collect(root,names,dest):
    records,transfers=[],{}
    original=js(root/"original_inventory.json")
    validate(original["revision"]==BASE and len(original["models"])==104,"original manifest")
    u=U/"unidev01"
    spec=protocol(U)
    validate(spec["version"]==DATA and git("-C",U/"UniVTAC","rev-parse","HEAD")==REV,"source version")
    cache=u/"cache"/TASK
    cache_meta=js(cache/"complete.json")
    validate(cache_meta["source"]==fingerprints() and cache_meta["spec"]==spec,"training code mismatch")
    hash_map(cache,cache_meta["files"])
    ckpts={}
    for i in FM:
        p=u/"policy"/TASK/(i+"_s0")
        r=js(p/"completed.json")
        hash_map(p,r["sha256"])
        log=u/"logs"/(i+".log")
        validate(int(log.with_suffix(".rc").read_text())==0 and "RESULT "+TASK+" "+i in log.read_text(),
                 "training job status")
        plan=js(p/"manifest.json")
        validate(all(plan[k]==v for k,v in policy_spec(cache,TASK,i,0).items()),"unmatched training plan")
        steps=[json.loads(line)["step"] for line in (p/"progress.jsonl").read_text().splitlines()]
        validate(steps==list(range(500,8001,500)) and plan["train"]==515,"wrong training budget")
        ckpts[i]=dict(revision=plan["git"],steps=steps[-1],order=r["order"],sha256=r["sha256"],
                       stdout=checksum(log),config=plan["config_sha256"],job_exit=0)
    validate(len({t["order"] for t in ckpts.values()})==1,"training order")
    archives=defaultdict(list)
    for p in U.glob("deploy*.tar"):
        archives[checksum(p)].append(p.name)
    for k in ["control01","control02","rgb01","replay02",*names]:
        s=U/"output"/k
        seal=s.with_suffix(".sha256")
        subprocess.run(["sha256sum","--quiet","-c",str(seal.resolve())],cwd=s,check=True)
        archive=(s/"source.sha256").read_text().strip()
        validate(archives[archive],"undeclared deployment")
        info=dict(archive=archive,packages=sorted(archives[archive]),transfer=checksum(seal),
                  log=checksum(s/"sim.log"),command=checksum(s/"command.txt"),
                  simulation_exit=int((s/"exit_code").read_text()) if (s/"exit_code").exists() else None)
        if k in ("control02","rgb01"):
            proof=js(s/"complete.json")
            info.update(verify_termination(s,"control" if k=="control02" else "rgb",proof))
            plan=js(s/"plan.json")
            hash_map(Path("scripts"),plan["implementation"])
            validate(proof["plan"]==checksum(s/"plan.json"),"source plan receipt")
            info["complete"]=checksum(s/"complete.json")
            info["plan"]=proof["plan"]
            info["episodes"]=proof["episodes"]
            used=js(s/"reused.json")
            for name,item in used.items():
                old=s.parent/item["source"]
                validate(js(old/"plan.json")==plan and checksum(old/name/"result.json")==
                    item["result"]==checksum(s/name/"result.json"),"unmatched prior record")
                hash_map(old/name,proof["results"][name]["files"])
            info["reused"]=used
        if k=="replay02":
            validate(info["simulation_exit"]==0 and (s/"verified").read_text().strip()=="replay","replay seal")
        if k in names:
            proof=js(s/"complete.json")
            info.update(revision=(root/(k+".revision")).read_text().strip(),complete=checksum(s/"complete.json"),
                        bridge=checksum(root/(k+".log")),inputs=proof["inputs"],episodes=proof["episodes"])
            validate(checksum(root/k/"inputs.json")==proof["inputs"],"request proof")
            validate(f'WORKER_COMPLETE {proof["calls_this_run"]} {proof["inputs"]}' in (root/(k+".log")).read_text(),
                     "worker not complete")
        transfers[k]=info
    folders=["observed","training_reference","reference_checks","jpeg_inputs","jpeg_probe","jpeg_metrics"]
    folders+=["exact_probe","exact_metrics","delayed","late"] if names else []
    folders+=list(names)+[n+"_verified" for n in names]
    for k in folders:
        validate((root/k).is_dir(),"missing evidence "+k)
        for p in sorted((root/k).rglob("*")):
            if p.is_file():
                records.append(dict(file=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=checksum(p)))
    if names:
        for f in ["jpeg_probe","exact_probe","delayed","late"]:
            seal=js(root/f/"complete.json")
            hash_map(root/f,seal["files"])
            entry={"delayed":"fm_delayed_replay.py","late":"fm_late_replay.py"}.get(f,"fm_vision_probe.py")
            validate(seal["script"]==checksum(Path("scripts")/entry),"mismatched probe")
            p=root/{"jpeg_probe":"jpeg_inputs","late":names[-1]}.get(f,names[0])/"inputs.json"
            validate(seal.get("source_manifest",seal.get("inputs"))==checksum(p),"probe provenance")
        for name in [*names,"jpeg_probe","exact_probe","delayed","late"]:
            validate((root/(name+".exit")).read_text().strip()=="0","job not successful")
            for p in sorted(root.glob(name+".*")):
                if p.is_file():
                    records.append(dict(file=p.name,bytes=p.stat().st_size,sha256=checksum(p)))
        records.append(dict(file="decision.md",bytes=(root/"decision.md").stat().st_size,
                            sha256=checksum(root/"decision.md")))
    dest.mkdir(exist_ok=False,parents=True)
    table(dest/"evidence.csv",records)
    save_json(dest/"evidence.json",dict(base=BASE,revision=git("rev-parse","HEAD"),data=DATA,task=TASK,
        official=REV,isaaclab=git("-C",U/"IsaacLab","rev-parse","HEAD"),
        original_inventory=checksum(root/"original_inventory.json"),cache=checksum(cache/"complete.json"),
        cache_revision=cache_meta["git"],train=ckpts,rollouts=transfers,inputs=checksum(dest/"evidence.csv"),
        argv=sys.argv,script=checksum(__file__)))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--names",nargs="*",default=[])
    opt=a.parse_args()
    collect(opt.root,opt.names,opt.out)
