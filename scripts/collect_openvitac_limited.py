"""Bound OpenViTac simulator lifetimes on low-memory hosts. Same cohort and recorder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

from collect_openvitac_native import CLASSES,TASKS,protocol,record,save_json,sha


def capture(base,key,limit):
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    folder = base/key
    folder.mkdir(parents=True,exist_ok=True)
    plan = protocol(key)
    log = folder/"manifest.json"
    if log.exists():
        if json.loads(log.read_text())!=plan:
            raise ValueError("changed manifest")
    else:
        save_json(log,plan)
    names = plan["split"]["train"]+plan["split"]["val"]
    results,pending = {},[]
    for row in names:
        path = folder/(row+".json")
        if not path.is_file():
            pending.append(row)
            continue
        info = json.loads(path.read_text())
        if info["seed"]!=plan["seeds"][row] or not info["success"] or info["sha256"]!=sha(folder/(row+".npz")):
            raise ValueError("corrupted collection")
        results[row] = info
    if pending:
        with sim.launch(dt=1/120) as cfg:
            task = resolve_task(key,sensor="gsmini")
            sim.require_tactile_worker(task.actors,tactile_worker=True)
            with sim.Env(task,cfg,evaluate_success=True) as env:
                for row in pending[:limit]:
                    seed = plan["seeds"][row]
                    print("START",key,row,seed,flush=True)
                    d,seconds = record(env,task,seed)
                    label = "fixed"
                    if key in CLASSES:
                        label = random.Random(seed).choice(CLASSES[key])
                        if env.randomization.metadata[key.split("_")[0]+"_label"]!=label:
                            raise ValueError("wrong class")
                    path = folder/(row+".npz")
                    with path.open("xb") as f:
                        np.savez_compressed(f,**d)
                    info = dict(seed=seed,frames=len(d["state"]),ticks=len(d["commands"]),
                                sha256=sha(path),label=label,success=True,seconds=seconds)
                    del d
                    save_json(folder/(row+".json"),info)
                    results[row] = info
                    print("DONE",key,row,seed,seconds,info["frames"],label,flush=True)
    if len(results)==len(names):
        if not (folder/"complete.json").exists():
            save_json(folder/"complete.json",{k:results[k] for k in names})
        if json.loads((folder/"complete.json").read_text())!=results:
            raise ValueError("changed completed set")
        print("COMPLETE",key,len(results),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--limit",choices=(1,2),type=int,default=2)
    a = p.parse_args()
    capture(a.root,a.task,a.limit)
