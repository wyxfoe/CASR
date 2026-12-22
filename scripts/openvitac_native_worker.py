"""Deployed OpenViTac development policies. No simulator state outside public sensors."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from casr_stdio import Channel
from collect_openvitac_native import TASKS,protocol
from openvitac_fm import condition,digest,sample
from openvitac_policy import sim_state,sim_targets
from openvitac_readout import build_readout
from openvitac_transfer import pack_history,receive,send
from tacmind_features import MODES,calibrate,encoders,jepa_sha,tactile_tokens,visual_tokens
from tacmind_rollout import checksum,read,require
from train_openvitac_native import EXEC,H,NFE,STEPS,TOK,config,policy_spec
from train_tacmind import noise,readout


def valid_history(state,rgb,touch):
    require(state.shape==(9,8) and np.isfinite(state).all() and rgb.shape==(4,2,256,256,3)
            and touch.shape==(32,2,28,16) and rgb.dtype==touch.dtype==np.uint8,"bad observation")


class Policies:
    def __init__(self,root,task,group,pi):
        self.task,self.pi = task,pi
        self.device = torch.device("cuda:0")
        self.models,self.hashes,self.checks = {},[],[]
        local = not pi and (root/task/"complete.json").exists()
        base = root if local else root/"native/stage01"
        data = base/task if local else base/"record"/task
        spec = protocol(task)
        require(read(data/"manifest.json")==spec,"unregistered demonstrations")
        key = spec["split"]["val"][0]
        path = data/(key+".npz")
        require(checksum(path)==read(data/"complete.json")[key]["sha256"],"changed validation row")
        with np.load(path) as z:
            row = z["state"][0],z["video"][0],z["touch"][0]
        packet = pack_history(deque([row]*32))
        self.arms = ("pi05",) if pi else MODES
        if not pi:
            torch.set_float32_matmul_precision("high")
            self.vm,self.ae = encoders(TOK,self.device)
            with np.load(base/"cache"/task/"sensor.npz") as cal:
                calibrate(self.ae,cal["rest"],cal["scale"])
        for arm in self.arms:
            out = (root if local else root/"policy")/group/task/(arm+"_s0")
            files = read(out/"completed.json")["sha256"]
            m = read(out/"manifest.json")
            for name in ("manifest.json","val.npz"):
                require(checksum(out/name)==files[name],"modified artifact")
            require(m["config_sha256"]==digest(m["config"]) and m["split"]==digest(spec),"wrong split")
            if pi:
                from openpi.policies.policy_config import create_trained_policy
                from openpi.shared import normalize
                from train_openvitac_pi import setup
                cfg = setup(root,task,out,STEPS,0)
                ckpt = cfg.checkpoint_dir/str(STEPS)
                file = str((ckpt/"model.safetensors").relative_to(out))
                stats = ckpt/"assets"/cfg.data.repo_id
                require(not m["smoke"] and m["config"]["task"]==task and m["config"]["seed"]==0 and
                        m["config"]["steps"]==STEPS and m["config"]["prefix"]==EXEC
                        and m["data"][key]==checksum(path) and checksum(out/file)==files[file]
                        and checksum(stats/"norm_stats.json")==files[str((stats/"norm_stats.json").relative_to(out))],
                        "wrong pi0.5 weights or data")
                self.model = create_trained_policy(cfg,ckpt,norm_stats=normalize.load(stats),
                                                   pytorch_device="cuda:0")
            else:
                file = "policy.pt"
                require(checksum(out/file)==files[file] and m["config"]==config(task,arm,0),
                        "wrong FM checkpoint")
                ck = torch.load(out/file,weights_only=True,map_location="cpu")
                expected = policy_spec(base/"cache",task,arm,0)
                require(ck["spec"]==expected and all(m[k]==v for k,v in expected.items())
                        and m["jepa"]==jepa_sha() and m["tok"]==checksum(TOK)
                        and m["origin"]==checksum(data/"complete.json")
                        and m["sensor"]==checksum(base/"cache"/task/"sensor.npz"),"incompatible FM rollout")
                net = build_readout(arm,32,self.device)
                net.load_state_dict(ck["state"],strict=True)
                self.models[arm] = net.eval(),{k:v.to(self.device) for k,v in ck["norm"].items()}
            seed = spec["seeds"][key]
            pred = self.predict(arm,seed,0,**packet)
            with np.load(out/"val.npz") as old:
                require(old["ids"][0].tolist()==[seed,0],"incorrect validation origin")
                reference = old["native"][0,0]
            error = abs(pred-reference).max()
            print("CHECK",task,arm,float(error),flush=True)
            np.testing.assert_allclose(pred,reference,atol=.02 if pi else .005,rtol=.01)
            self.hashes.append(np.frombuffer(bytes.fromhex(files[file]),dtype="u1"))
            self.checks.append(error)

    @torch.inference_mode()
    def predict(self,arm,seed,t,state,rgb,touch):
        valid_history(state,rgb,touch)
        if self.pi:
            from train_openvitac_pi import obs
            from train_tacmind_pi import epsilon
            raw = obs(self.task,sim_state(state[-1]),*rgb[-1])
            eps = epsilon(0,self.task,[(seed,t)])[0].numpy()
            return self.model.infer(raw,noise=eps)["actions"].astype("f")
        net,norm = self.models[arm]
        q = condition(np.stack([sim_state(x) for x in state]))
        c = (torch.as_tensor(q[None],device=self.device)-norm["cm"])/norm["cs"]
        v = torch.as_tensor(rgb,device=self.device).permute(0,1,4,2,3)
        tokens = visual_tokens(self.vm,v,np.arange(4)[None])
        z = tactile_tokens(self.ae,torch.as_tensor(touch,device=self.device),np.arange(32)[None])
        flow = readout(net,z.float(),tokens)
        eps = noise(0,self.task,seed,t).to(self.device).unsqueeze(0)
        y = sample(flow,c,eps,NFE)*norm["ys"]+norm["ym"]
        return y[0].cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--pi",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    worker = Policies(a.root,a.task,a.group,a.pi)
    wire = Channel(timeout=2400)
    send(wire,weights=np.stack(worker.hashes),preflight=np.asarray(worker.checks),
         execution=EXEC,task=TASKS.index(a.task))
    scenes = protocol(a.task)["control_scenes"]
    calls = 0
    last = {}
    while True:
        packet = receive(wire)
        if not packet:
            break
        arm,seed,t = map(int,packet.pop("key"))
        require(0<=arm<len(worker.arms) and seed in scenes and t==last.get((arm,seed),-EXEC)+EXEC,
                "unregistered execution")
        last[arm,seed] = t
        block = worker.predict(worker.arms[arm],seed,t,**packet)
        require(block.shape==(H,8) and np.isfinite(block).all(),"invalid chunk")
        send(wire,block=block,target=sim_targets(block[:EXEC]))
        calls += 1
    send(wire,calls=calls)
    print("COMPLETE",a.task,calls,flush=True)


if __name__=="__main__":
    main()
