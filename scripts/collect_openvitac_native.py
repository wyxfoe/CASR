"""Small commanded-action cohort for OpenViTac on its native simulation release.

Paired state and expert setpoint at 60 Hz with causal sensing. No public demonstration
is reassigned or relabeled. This development collection is separate from all test seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import runpy
import time

import numpy as np

from collect_casr_crossed import canonical,save_json,sha
from openvitac_commands import TASKS
from openvitac_transfer import observe

ROOT = Path(__file__).resolve().parents[1]
split_names = runpy.run_path(str(ROOT/"tacloop/splits.py"))["split_names"]

RELEASE = "1bf4d29a91eb52406919f4f6cd1e54e4e379e441"
CLASSES = {"weight_classification":("light","heavy"),
           "hardness_classification":("hard","soft")}


def balanced_seeds(start,count):
    """Stratify the released two-class randomizer without inspecting actions or outcomes."""
    if count%2:
        raise ValueError("class-balanced cohorts need an even size")
    groups = [[],[]]
    for seed in range(start,start+100):
        bucket = groups[random.Random(seed).choice((0,1))]
        if len(bucket)<count//2:
            bucket.append(seed)
        if sum(map(len,groups))==count:
            return [s for pair in zip(*groups) for s in pair]
    raise ValueError("could not balance seeds")


def schedule():
    split = dict(zip(("train","val","reserved"),split_names([f"demo_{i:02d}" for i in range(20)])))
    seeds = {}
    for j,(part,rows) in enumerate(split.items()):
        seeds.update(zip(rows,balanced_seeds(7200+100*j,len(rows))))
    dev = balanced_seeds(7800,4)
    if len(set(seeds.values()).union(dev))!=24 or [len(x) for x in split.values()]!=[16,2,2]:
        raise ValueError("overlapping development rows")
    return dict(split=split,seeds=seeds,control_scenes=dev)


def protocol(task):
    return dict(**schedule(),task=task,release=RELEASE,source={name:sha(ROOT/"scripts"/name)
                for name in ("collect_openvitac_native.py","collect_casr_crossed.py",
                             "openvitac_commands.py","openvitac_transfer.py")},
                representation="physical targets from raw.action, canonical seven arm joints and finger mean in m",
                sample="60 Hz, observation before interval, last commanded target of 1 or 2 physics ticks",
                dt=1/120,horizon=16,scope="development only, original task randomizer, no test collection")


def record(env,task,seed):
    start = time.monotonic()
    obs = env.reset(seed=seed)
    actor = task.expert(task)
    order = tuple(env.scene.arm.joint_names)
    index = [order.index(k) for k in (*task.embodiment.arm.arm_joints,*task.embodiment.gripper.joints)]
    if sorted(index)!=list(range(9)):
        raise ValueError("invalid joint map")
    state,video,touch,actions,targets,post,ticks = [],[],[],[],[],[],[]
    end = None
    while len(actions)<env.max_steps:
        q,v,z = observe(obs)
        np.testing.assert_allclose(q,canonical(obs.joint_pos,index),atol=1e-6)
        previous = len(actions)
        for _ in range(2):
            command = actor.step(env.scene)
            if command is None:
                raise ValueError("expert ended without success")
            end = env.step(command)
            obs = end.obs
            actions.append(canonical(obs.raw.action,index))
            if end.success or end.truncated:
                break
        ticks.append((previous,len(actions)))
        state.append(q)
        video.append(v)
        touch.append(z)
        targets.append(actions[-1])
        post.append(np.asarray(obs.state).copy())
        if end.success or end.truncated:
            break
    if not end.success:
        raise ValueError(f"expert failed at the predefined seed {seed}")
    data = {k:np.stack(a) for k,a in dict(state=state,video=video,touch=touch,commands=actions,
                                           target=targets,post=post,ticks=ticks).items()}
    validate(data)
    return data,round(time.monotonic()-start,3)


def validate(d):
    n = len(d["state"])
    expected = {"video":(n,2,256,256,3),"touch":(n,2,28,16),"state":(n,8),
                "target":(n,8),"post":(n,8),"ticks":(n,2),"commands":(len(d["commands"]),8)}
    if n<16 or set(d)!=set(expected) or any(d[k].shape!=s or not np.isfinite(d[k]).all()
                                          for k,s in expected.items()):
        raise ValueError("incomplete recording")
    if d["touch"].dtype!=np.uint8 or d["video"].dtype!=np.uint8 or len(d["commands"]) not in (2*n,2*n-1):
        raise ValueError("bad sensors or rate")
    first = np.arange(n)*2
    stop = np.minimum(first+2,len(d["commands"]))
    np.testing.assert_array_equal(d["ticks"],np.column_stack([first,stop]))
    np.testing.assert_array_equal(d["target"],d["commands"][stop-1])
    np.testing.assert_array_equal(d["state"][1:],d["post"][:-1])


def collect(base,task_id,sim,cfg):
    from openvitac_cli.runner import resolve_task
    folder = base/task_id
    folder.mkdir(parents=True,exist_ok=True)
    plan = protocol(task_id)
    if (folder/"manifest.json").exists():
        if json.loads((folder/"manifest.json").read_text())!=plan:
            raise ValueError("changed cohort definition")
    else:
        save_json(folder/"manifest.json",plan)
    task = resolve_task(task_id,sensor="gsmini")
    sim.require_tactile_worker(task.actors,tactile_worker=True)
    results = {}
    with sim.Env(task,cfg,evaluate_success=True) as env:
        for row in plan["split"]["train"]+plan["split"]["val"]:
            seed = plan["seeds"][row]
            data,stamp = folder/(row+".npz"),folder/(row+".json")
            if stamp.exists():
                result = json.loads(stamp.read_text())
                if result["sha256"]!=sha(data) or result["seed"]!=seed or not result["success"]:
                    raise ValueError("invalid previous collection")
            else:
                print("START",task_id,row,seed,flush=True)
                d,seconds = record(env,task,seed)
                if task_id in CLASSES:
                    label = random.Random(seed).choice(CLASSES[task_id])
                    field = task_id.split("_")[0]+"_label"
                    if env.randomization.metadata[field]!=label:
                        raise ValueError("randomization mismatch")
                else:
                    label = "fixed"
                with data.open("xb") as f:
                    np.savez_compressed(f,**d)
                result = dict(seed=seed,frames=len(d["state"]),ticks=len(d["commands"]),
                              sha256=sha(data),label=label,success=True,seconds=seconds)
                save_json(stamp,result)
                print("DONE",task_id,row,seed,seconds,result["frames"],label,flush=True)
            results[row] = result
    if (folder/"complete.json").exists():
        if json.loads((folder/"complete.json").read_text())!=results:
            raise ValueError("modified episode list")
    else:
        save_json(folder/"complete.json",results)
    print("COMPLETE",task_id,len(results),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    a = p.parse_args()
    import openvitac_sim as sim
    with sim.launch(dt=1/120) as cfg:
        for key in a.tasks:
            collect(a.root,key,sim,cfg)


if __name__=="__main__":
    main()
