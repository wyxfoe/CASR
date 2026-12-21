"""Recover a complete quartet after an observed dual-camera rendering failure."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import numpy as np

from collect_casr_challenge import GROUPS,protocol
from collect_casr_crossed import collect,paired_task,validate_pair,save_json,sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--group",choices=GROUPS,required=True)
    a = p.parse_args()
    out,old = a.out.resolve(),a.original.resolve()
    manifest = json.loads((old/"manifest.json").read_text())
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if manifest!=dict(**protocol(),openvitac=revision):
        raise ValueError("changed protocol")
    prior = json.loads((old/"complete.json").read_text())
    if len(prior)!=4*len(GROUPS) or any(sha(old/k)!=v["sha256"] for k,v in prior.items()):
        raise ValueError("damaged or incomplete prior acquisition")
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"manifest.json",manifest)
    save_json(out/"recovery.json",dict(group=a.group,previous=sha(old/"complete.json"),
              reason="no visible targets in either mass clip on one layout",method=sha(__file__)))
    records = {}
    for name in GROUPS:
        if name!=a.group:
            shutil.copytree(old/name,out/name)
            records.update({k:v for k,v in prior.items() if k.startswith(name+"/")})
    directory = out/a.group
    directory.mkdir()
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    base = resolve_task("weight_classification",sensor="gsmini")
    sim.require_tactile_worker(base.actors,tactile_worker=True)
    with sim.launch(dt=1/120) as cfg:
        for layout in (0,1):
            task = paired_task(base,a.group,layout)
            with sim.Env(task,cfg,evaluate_success=False) as env:
                for m in (0,1):
                    print("START",a.group,layout,m,flush=True)
                    path = directory/f"l{layout}_m{m}.npz"
                    arrays,rec = collect(env,task,m,layout)
                    with path.open("xb") as f:
                        np.savez_compressed(f,**arrays)
                    rec.update(sha256=sha(path))
                    save_json(path.with_suffix(".json"),rec)
                    print("DONE",a.group,layout,m,rec,flush=True)
                    records[str(path.relative_to(out))] = rec
        validate_pair(directory)
        save_json(out/"complete.json",records)
        print("FINISHED",len(records),"recordings including recovered quartet",flush=True)


if __name__=="__main__":
    main()
