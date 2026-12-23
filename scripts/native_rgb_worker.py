"""Offline-host deployment of RGB ACT and DP. No simulator-only inputs."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import torch

from casr_stdio import Channel
from collect_openvitac_native import TASKS
from openvitac_fm import digest
from openvitac_policy import sim_targets
from openvitac_transfer import receive,send
from tacmind_rollout import read,require,checksum
from train_native_rgb import (ARM, H, EXEC, STEPS, UNI, OPTIONS, block, build, source, paths, inputs,
                              sample_seed, deploy_inputs, executed)
from univtac_data import SEEDS


class Deployment:
    def __init__(self,root,group,task):
        from safetensors.torch import load_model
        self.task=task
        self.dev=torch.device("cuda:0")
        self.nets={}
        self.weights=[]
        self.preflight=[]
        folder,reference=paths(root,task)
        book,tr,va,files=source(folder,task)
        self.seeds=SEEDS if task==UNI else book["control_scenes"]
        x,y,rgb=inputs(folder,task,book,files,va[0])
        # inputs() returns normalized state. Use the original observations when
        # testing the deployment decoder, to include the conversion exactly once.
        if task==UNI:
            from univtac_data import episode
            raw=episode(folder,files[va[0]])[0]
        else:
            with np.load(folder/(va[0]+".npz")) as f:
                raw=f["state"]
        for arm in ARM:
            out=root/"policy"/group/task/(arm+"_s0")
            stamp=read(out/"completed.json")
            m=read(out/"manifest.json")
            for k,h in stamp["sha256"].items():
                require(checksum(out/k)==h,"changed artifact")
            cfg=m["config"]
            require(stamp["steps"]==cfg["steps"]==STEPS and cfg["seed"]==0 and cfg["prefix"]==EXEC and
                    cfg["prefix_start"]==int(arm=="diffusion") and cfg["action_offset"]==int(task==UNI)
                    and m["task"]==task and m["policy"]==arm and m["split_sha256"]==digest(book)
                    and m["config_sha256"]==digest(cfg) and m["data"]=={k:v["sha256"] for k,v in files.items()}
                    and stamp["order_sha256"]==read(reference/"completed.json")["order"]
                    and m["shared"]==checksum(Path(__file__).with_name("train_rgb_baseline.py"))
                    and m["source"]==checksum(Path(__file__).with_name("train_native_rgb.py")),"training mismatch")
            net=build(arm)
            require(checksum(inspect.getfile(type(net)))==m["lerobot"],"wrong LeRobot deployment")
            load_model(net,str(out/"model.safetensors"),strict=True)
            self.nets[arm]=net.eval()
            errors=[]
            seed=files[va[0]]["seed"]
            with np.load(out/"val.npz") as z:
                for i,t in enumerate((0,1,8)):
                    require(z["ids"][t].tolist()==[seed,t],"unmatched singleton time")
                    np.testing.assert_array_equal(z["target"][t],y[t:t+EXEC])
                    ix=[max(0,t-1),t]
                    pred=self.predict(arm,seed,t,raw[ix],rgb[ix])
                    errors.append(float(np.abs(pred-z["singleton"][i]).max()))
                    np.testing.assert_allclose(pred,z["singleton"][i],rtol=1e-4,atol=1e-5)
            self.weights.append(np.frombuffer(bytes.fromhex(stamp["sha256"]["model.safetensors"]),dtype="u1"))
            self.preflight.append(max(errors))
            print("CHECK",task,arm,errors,flush=True)

    @torch.inference_mode()
    def predict(self,arm,seed,t,state,rgb):
        data=deploy_inputs(arm,state,rgb,self.dev)
        torch.manual_seed(sample_seed(self.task,seed,t))
        raw=block(self.nets[arm],arm,data)[0].cpu().numpy()
        require(raw.shape==(H,8) and np.isfinite(raw).all(),"invalid prediction")
        return raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=OPTIONS,required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    worker=Deployment(args.root,args.group,args.task)
    if args.check:
        return
    ch=Channel(timeout=2400)
    send(ch,weights=np.stack(worker.weights),preflight=np.array(worker.preflight),execution=EXEC,
         task=TASKS.index(args.task) if args.task!=UNI else -1)
    calls=0
    last={}
    while True:
        d=receive(ch)
        if not d:
            break
        k,seed,t=map(int,d.pop("key"))
        require(set(d)=={"rgb","state"} and 0<=k<len(ARM) and seed in worker.seeds
                and t==last.get((k,seed),-EXEC)+EXEC,"invalid sensor request")
        last[k,seed]=t
        u=worker.predict(ARM[k],seed,t,**d)
        cmd=executed(u,ARM[k])
        if args.task==UNI:
            target=cmd.copy()
            target[:,7]*=.04
        else:
            target=sim_targets(cmd)
        send(ch,block=u,target=target)
        calls+=1
    send(ch,calls=calls)
    print("COMPLETE",args.task,calls,flush=True)


if __name__=="__main__":
    main()
