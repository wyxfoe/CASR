"""Online policy-only OpenViTac simulations, fresh resets and official task success."""
from __future__ import annotations

import argparse
from collections import deque
import uuid
import os
from pathlib import Path
import time

import numpy as np

from casr_stdio import Channel
from casr_physical_record import RecordedScene,check_saved
from collect_casr_crossed import canonical,save_json,sha
from collect_openvitac_native import RELEASE,TASKS,protocol
from openvitac_transfer import observe,pack_history,send,receive
from tacmind_rollout import MODES,read,require

EXEC = 8
RGB = ("act","diffusion")


def schedule(task,pi,group=""):
    """Shared seeds, rotate method order by scene. Weights and latent draw fixed."""
    modes = ("pi05",) if pi else RGB if group.startswith("rgbnative") else MODES
    scenes = protocol(task)["control_scenes"]
    return [(scene,arm) for i,scene in enumerate(scenes)
            for arm in modes[i%len(modes):]+modes[:i%len(modes)]]


def get_plan(task,pi,reply,group):
    rgb = group.startswith("rgbnative")
    require(not (pi and rgb),"incompatible mode flags")
    modes = ("pi05",) if pi else RGB if rgb else MODES
    require(reply["weights"].shape==(len(modes),32) and int(reply["task"])==TASKS.index(task)
            and int(reply["execution"])==EXEC and np.isfinite(reply["preflight"]).all(),"bad handshake")
    return dict(task=task,release=RELEASE,variants=list(modes),weights={k:h.tobytes().hex()
                for k,h in zip(modes,reply["weights"])},group=group,seed=0,draw=0,horizon=16,
                prefix=EXEC,dt=1/120,ticks_per_command=2,scenes=protocol(task)["control_scenes"],
                scoring="env.step.success at any tick, no expert prefix, native time limit",
                source=sha(Path(__file__)),scope="development only, nominal randomizer",
                **(dict(prefix_start={"act":0,"diffusion":1},rgb_steps=[-1,0]) if rgb else {}))


def sensor_packet(history,arm):
    if arm not in RGB:
        return pack_history(history)
    recent = (history[-2],history[-1])
    return dict(state=np.stack([x[0] for x in recent]),rgb=np.stack([x[1] for x in recent]))


def trial(env,task,wire,seed,arm,plan,base):
    start = time.monotonic()
    observation = env.reset(seed=seed)
    tag = f"{seed}_{arm}"
    recorder = None
    # Keep partial traces on disk when a previous process stopped before publishing its episode.
    for p in [base/(tag+".npz"),*((base/"physical").glob(tag+".*"))]:
        if p.exists() and p.suffix in (".npz",".json",".zip"):
            p.rename(p.with_name(p.name+".partial_"+uuid.uuid4().hex))
    if plan["task"] in ("weight_classification","hardness_classification"):
        # Trace only. No target or simulator state is included in the wire packet.
        recorder = RecordedScene(env,base/"physical",tag)
        recorder.add(observation)
    order = tuple(env.scene.arm.joint_names)
    index = [order.index(k) for k in (*task.embodiment.arm.arm_joints,*task.embodiment.gripper.joints)]
    require(sorted(index)==list(range(9)),"incorrect embodiment")
    history = deque([observe(observation)]*32,maxlen=32)
    state = [history[-1][0]]
    ee = [np.array(observation.ee_pos,copy=True)]
    requested,actual,blocks,latency = [],[],[],[]
    end = None
    while len(actual)<env.max_steps:
        key = np.array([plan["variants"].index(arm),seed,len(requested)])
        packet = sensor_packet(history,arm)
        t = time.perf_counter()
        send(wire,key=key,**packet)
        reply = receive(wire)
        latency.append((time.perf_counter()-t)*1e3)
        y,a = reply["block"],reply["target"]
        require(y.shape==(16,8) and a.shape==(EXEC,8) and np.isfinite(y).all()
                and np.isfinite(a).all(),"invalid local command")
        blocks.append(y)
        for cmd in a:
            requested.append(cmd.copy())
            for _ in range(2):
                end = env.step(cmd)
                observation = end.obs
                actual.append(canonical(observation.raw.action,index))
                if recorder is not None:
                    recorder.add(observation,end.success or end.truncated,actual[-1])
                state.append(np.asarray(observation.state,dtype="f").copy())
                ee.append(np.array(observation.ee_pos,copy=True))
                if end.success or end.truncated or len(actual)==env.max_steps:
                    break
            if end.success or end.truncated or len(actual)==env.max_steps:
                break
            history.append(observe(observation))
        if end.success or end.truncated:
            break
        if len(requested)%160==0:
            print("STEP",seed,arm,len(requested),len(actual),flush=True)
    require(end is not None and (end.success or end.truncated or len(actual)==env.max_steps),"early stop")
    arrays = dict(observed=np.stack(state),ee=np.stack(ee),requested=np.stack(requested),
                  actual=np.stack(actual),blocks=np.stack(blocks),ms=np.asarray(latency))
    require(all(np.isfinite(v).all() for v in arrays.values()),"invalid trace")
    name = f"{seed}_{arm}"
    trace = base/(name+".npz")
    with trace.open("xb") as f:
        np.savez_compressed(f,**arrays)
    info = dict(task=plan["task"],mode=arm,seed=seed,success=bool(end.success),truncated=bool(end.truncated),
                weights=plan["weights"][arm],max_ticks=int(env.max_steps),ticks=len(actual),
                controls=len(requested),replans=len(latency),sha256=sha(trace),
                elapsed_seconds=time.monotonic()-start)
    if recorder is not None:
        recorder.finish(seed=seed,arm=arm,success=info["success"],truncated=info["truncated"])
        info["physical_sha256"] = sha(base/"physical"/(tag+".json"))
    save_json(base/(name+".json"),info)
    print("RESULT",plan["task"],seed,arm,info["success"],info["ticks"],flush=True)
    return len(latency)


def run(args):
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    wire = Channel(os.dup(3),os.dup(4),timeout=1800)
    reply = receive(wire)
    plan = get_plan(args.task,args.pi,reply,args.group)
    base = args.out/args.task/args.group
    base.mkdir(parents=True,exist_ok=True)
    path = base/"manifest.json"
    if path.exists():
        require(read(path)==plan,"changed rollout")
    else:
        save_json(path,plan)
    proof = base/"preflight.json"
    if not proof.exists():
        save_json(proof,dict(max_abs_by_policy=reply["preflight"].tolist(),policies=plan["variants"]))
    print("PREFLIGHT",args.task,reply["preflight"],flush=True)
    require(args.task in ("weight_classification","hardness_classification"),"classification only")
    cases = schedule(args.task,args.pi,args.group)
    todo = [(s,m) for s,m in cases if not (base/f"{s}_{m}.json").is_file()]
    calls = 0
    with sim.launch(dt=1/120) as cfg:
        task = resolve_task(args.task,sensor="gsmini")
        sim.require_tactile_worker(task.actors,tactile_worker=True)
        with sim.Env(task,cfg,evaluate_success=True) as env:
            for seed,arm in todo[:args.limit]:
                print("START",args.task,seed,arm,flush=True)
                calls += trial(env,task,wire,seed,arm,plan,base)
        send(wire)
        require(int(receive(wire)["calls"])==calls,"model call count mismatch")
        rows = {}
        for s,m in cases:
            key = f"{s}_{m}"
            if (base/(key+".json")).is_file():
                record = read(base/(key+".json"))
                require(record["sha256"]==sha(base/(key+".npz")) and record["weights"]==plan["weights"][m]
                        and (record["seed"],record["mode"])==(s,m),"changed or misassigned trial")
                require(record["physical_sha256"]==sha(base/"physical"/(key+".json")) and
                        check_saved(base/"physical",key),"unverified physical record")
                rows[key] = record
        if len(rows)==len(cases):
            save_json(base/"complete.json",rows)
            print("COMPLETE",args.task,len(rows),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--pi",action="store_true")
    p.add_argument("--limit",type=int,choices=(1,2,4,8,16),default=2)
    run(p.parse_args())
