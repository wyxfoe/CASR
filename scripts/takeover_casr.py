"""M03. One expert lift then 48 live 60 Hz targets. No privileged input to inference."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np

from collect_casr_challenge import GROUPS,protocol
from collect_casr_crossed import HISTORY, PREFIX, ROOT, TRANSFER, VIDEO_TICKS, paired_task, save_json, sha
from openvitac_transfer import EXEC, REPLANS, block_pose, observe, pack_history, receive, result_metrics, send

MODES = ("vision","parallel","query","hybrid")
ARMS = MODES+("query_other_touch","query_other_layout")


def ordered(i,layout,mass):
    offset = (i*4+layout*2+mass)%len(ARMS)
    return ARMS[offset:]+ARMS[:offset]


def safety(x,msg):
    if not x:
        raise ValueError(msg)


class SensorWorker:
    def __init__(self,root):
        import torch
        from eval_casr_challenge import Frozen
        torch.set_num_threads(3)
        self.dev = torch.device("cuda:0")
        self.sensors = Frozen(root,self.dev)
        self.sensors.load_seed(0)
        self.models = {k:self.sensors.policy(k) for k in MODES}
        self.eps = torch.randn(REPLANS,16,8,device=self.dev,
                               generator=torch.Generator(device=self.dev).manual_seed(0))

    def predict(self,state,rgb,touch,model,step):
        import torch
        from casr_crossed_data import encode_video
        from openvitac_fm import condition, sample
        from openvitac_policy import sim_state,sim_targets
        from train_casr_crossed import MIDPOINT,bind
        model,step = int(model),int(step)
        safety(0<=model<len(MODES) and 0<=step<REPLANS,"unregistered policy or time")
        safety(state.shape==(9,8) and rgb.shape==(4,2,256,256,3) and touch.shape==(32,2,28,16),
               "bad sensor payload")
        net,norm,_ = self.models[MODES[model]]
        with torch.inference_mode():
            if step==0:
                self.clip = rgb
                self.features = encode_video(self.sensors.vm,rgb[None],self.dev)
            np.testing.assert_array_equal(rgb,self.clip)
            data = condition(np.stack([sim_state(x) for x in state]))[None]
            c = (torch.as_tensor(data,device=self.dev)-norm["cm"])/norm["cs"]
            h = net["memory"].project(self.features.float())
            z = self.sensors.touch(touch[None]).float()
            flow = bind(net,"block1",z,h)
            x = sample(flow,c,self.eps[step:step+1],MIDPOINT)
            block = (x*norm["ys"]+norm["ym"])[0].cpu().numpy()
            return dict(target=sim_targets(block[:EXEC]),block=block)


def serve(root,fd):
    with socket.socket(fileno=fd) as sock:
        p = SensorWorker(root)
        send(sock,weights=np.stack([np.frombuffer(bytes.fromhex(p.models[m][-1]),dtype=np.uint8)
                                    for m in MODES]))
        while True:
            msg = receive(sock)
            if not msg:
                return
            send(sock,**p.predict(**msg))


def swap_inputs(archive,group,layout,mass,arm,rgb):
    """Use only pre-handoff donor data. No substituted future touch or proprioception."""
    if arm=="query_other_touch":
        with np.load(archive/group/f"l{layout}_m{mass^1}.npz") as donor:
            return rgb,donor["touch"][:HISTORY].copy()
    if arm=="query_other_layout":
        with np.load(archive/group/f"l{layout^1}_m{mass}.npz") as donor:
            return donor["video"].copy(),None
    safety(arm in MODES,"bad intervention")
    return rgb,None


def trial(env,task,archive,group,layout,mass,arm,sock,folder):
    t0 = time.monotonic()
    env.reset(seed=mass)
    expert = task.expert(task)
    history,video = deque(maxlen=HISTORY),[]
    for tick in range(1,PREFIX+1):
        act = expert.step(env.scene)
        safety(act is not None and expert.steps.index<4,"expert entered transport phase")
        obs = env.step(act).obs
        if tick in VIDEO_TICKS:
            video.append(observe(obs)[1])
        if tick>=PREFIX-2*(HISTORY-1) and tick%2==0:
            history.append(observe(obs))
    safety(expert.steps.index==3 and len(video)==4 and len(history)==HISTORY,"missed handoff")
    del expert
    observed = np.stack(video)
    memory,donor = swap_inputs(archive,group,layout,mass,arm,observed)
    mode = "query" if arm.startswith("query_") else arm
    states,objects,ee,sources,targets,chunks,sensors,requests = [],[],[],[],[],[],[],[]
    def log(obs):
        pos,source = block_pose(env,obs)
        objects.append(pos)
        sources.append(source)
        ee.append(np.array(obs.ee_pos,copy=True))
        states.append(np.array(obs.state,copy=True))
    log(obs)
    for step in range(REPLANS):
        packet = pack_history(history)
        packet["rgb"] = memory
        sensors.append(packet["touch"])
        if step==0 and donor is not None:
            packet["touch"] = donor
        requests.append(packet["touch"])
        send(sock,**packet,model=MODES.index(mode),step=step)
        action = receive(sock)
        block,commands = action["block"],action["target"]
        safety(block.shape==(16,8) and commands.shape==(EXEC,8)
               and np.isfinite(block).all() and np.isfinite(commands).all(),"unusable command")
        chunks.append(block)
        for cmd in commands:
            targets.append(cmd)
            for _ in range(2):
                obs = env.step(cmd).obs
                log(obs)
            history.append(observe(obs))
    safety(len(targets)==TRANSFER and len(states)==TRANSFER*2+1,"incomplete sequence")
    plate = env.randomization.metadata["target_plate"]
    goal = np.asarray(env.scene.object_pose(plate)[0])
    xyz = np.stack(objects)
    m = result_metrics(xyz,np.stack(ee),goal)
    sign = 1 if mass!=layout else -1
    safety(np.sign(goal[1])==sign,"wrong target side")
    record = dict(group=group,layout=layout,mass=mass,arm=arm,model=mode,
                  learned_setpoints=TRANSFER,goal=goal.tolist(),pose_source=sorted(set(sources)),
                  min_height_mm=float(1000*xyz[:,2].min()),
                  first_prefix_mm=float(1000*sign*(xyz[EXEC*2,1]-xyz[0,1])),
                  seconds=time.monotonic()-t0,**m)
    folder.mkdir(parents=True,exist_ok=False)
    f = folder/"trace.npz"
    with f.open("xb") as h:
        np.savez_compressed(h,objects=xyz,states=states,ee=ee,targets=targets,chunks=chunks,
                            video=observed,memory=memory,tactile=sensors,inputs=requests,goal=goal)
    record["sha256"] = sha(f)
    save_json(folder/"result.json",record)
    return record


def run(root,out,sock,weights,selection):
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    archive = out.parent/"expert"
    stamp = json.loads((archive/"complete.json").read_text())
    for f,r in stamp.items():
        safety(sha(archive/f)==r["sha256"],"modified donor")
    safety(len(stamp)==len(GROUPS)*4,"missing donor")
    source_files = [Path(__file__),ROOT/"scripts/eval_casr_challenge.py",
                    ROOT/"scripts/openvitac_policy.py",ROOT/"scripts/openvitac_transfer.py"]
    plan = dict(challenge=protocol(),arms=list(ARMS),source={p.name:sha(p) for p in source_files},
                calibration="SIM-14 frozen shared continuous AE, train-only reference and scale",
                weights={m:w.tobytes().hex() for m,w in zip(MODES,weights)},seed=0,draw=0,
                prefix=PREFIX,replans=REPLANS,execute=EXEC,donor_sha256=sha(archive/"complete.json"),
                other_touch="opposite-mass observed touch at handoff only, then native feedback",
                other_layout="opposite-layout pre-contact video for all six plans",
                openvitac=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    safety(plan["openvitac"]=="1bf4d29a91eb52406919f4f6cd1e54e4e379e441","simulator revision")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():
        safety(plan==json.loads((out/"manifest.json").read_text()),"changed protocol")
    else:
        save_json(out/"manifest.json",plan)
    base = resolve_task("weight_classification",sensor="gsmini")
    sim.require_tactile_worker(base.actors,tactile_worker=True)
    with sim.launch(dt=1/120) as cfg:
        for group in selection:
            index = GROUPS.index(group)
            for layout in (0,1):
                todo = [(m,k,out/group/f"l{layout}_m{m}_{k}") for m in (0,1) for k in ordered(index,layout,m)]
                missing = []
                for m,k,d in todo:
                    if (d/"result.json").exists():
                        r = json.loads((d/"result.json").read_text())
                        safety(sha(d/"trace.npz")==r["sha256"] and
                               (group,layout,m,k)==(r["group"],r["layout"],r["mass"],r["arm"]),"wrong trace")
                    else:
                        missing.append((m,k,d))
                if not missing:
                    continue
                task = paired_task(base,group,layout)
                with sim.Env(task,cfg,evaluate_success=False) as env:
                    for m,k,d in missing:
                        print("START",group,layout,m,k,flush=True)
                        r = trial(env,task,archive,group,layout,m,k,sock,d)
                        print("DONE",group,layout,m,k,round(r["signed_object_y_mm"],3),
                              round(r["end_object_z_mm"],2),round(r["seconds"],2),flush=True)
        send(sock)
        files = {str(q.relative_to(out)):sha(q) for q in sorted(out.glob("g*/*/result.json"))}
        safety(all(f"{g}/l{l}_m{m}_{a}/result.json" in files for g in selection
                   for l in (0,1) for m in (0,1) for a in ARMS),"partial group")
        if len(files)==len(GROUPS)*4*len(ARMS):
            save_json(out/"complete.json",dict(reports=files,manifest=sha(out/"manifest.json")))
        print("FINISHED",list(selection),len(files),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--serve",type=int)
    p.add_argument("--worker",type=Path)
    p.add_argument("--groups",choices=GROUPS,nargs="+",default=GROUPS)
    args = p.parse_args()
    root = args.root.resolve()
    if args.serve is not None:
        serve(root,args.serve)
        return
    env = {k:v for k,v in os.environ.items() if k in
           ("HOME","CUDA_VISIBLE_DEVICES","TMPDIR","TACLOOP_JEPA_DIR","LANG","LC_ALL","PATH")}
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="3",
               MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONNOUSERSITE="1")
    sock,child = socket.socketpair()
    command = [str(args.worker),"-u",str(Path(__file__).resolve()),"--root",str(root),
               "--serve",str(child.fileno())]
    with sock,child:
        proc = subprocess.Popen(command,pass_fds=(child.fileno(),),env=env,cwd=ROOT)
        child.close()
        sock.settimeout(480)
        try:
            weights = receive(sock)["weights"]
            safety(weights.shape==(len(MODES),32),"unverified checkpoint digests")
            run(root,args.out.resolve(),sock,weights,args.groups)
            safety(proc.wait(timeout=120)==0,"inference failure")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=25)


if __name__=="__main__":
    main()
