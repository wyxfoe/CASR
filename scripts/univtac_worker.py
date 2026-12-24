"""Sealed UniVTAC FM inference. No actor state, texture label, or expert motion on this channel."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from casr_stdio import Channel
from openvitac_fm import condition, digest, sample
from openvitac_native_worker import valid_history
from openvitac_policy import sim_state
from openvitac_readout import build_readout
from openvitac_transfer import pack_history, receive, send
from tacmind_features import calibrate, encoders, jepa_sha, tactile_tokens, visual_tokens
from tacmind_rollout import checksum, read, require
from train_openvitac_native import NFE, TOK
from train_tacmind import noise, readout
from train_univtac import policy_spec
from univtac_data import TASK, H, EXEC, SEEDS, MODES, episode, protocol


class Policies:
    def __init__(self, root):
        dev = torch.device("cuda:0")
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        cache = root / "cache" / TASK
        record = read(cache / "complete.json")
        src = protocol(root)
        require(record["spec"] == src and record["tok"] == checksum(TOK)
                and record["jepa"] == jepa_sha(), "incorrect source contract")
        self.vm,self.ae = encoders(TOK,dev)
        require(checksum(cache/"sensor.npz")==record["files"]["sensor.npz"],"sensor calibration changed")
        with np.load(cache/"sensor.npz") as data:
            calibrate(self.ae, data["rest"], data["scale"])
        self.models, self.weights, self.errors = {}, [], []
        order = set()
        val = src["files"][src["val"][0]]
        q, rgb, pad = episode(root,val)
        for arm in MODES:
            folder = root / "policy" / TASK / (arm+"_s0")
            stamp = read(folder/"completed.json")
            order.add(stamp["order"])
            for key,h in stamp["sha256"].items():
                require(checksum(folder/key)==h, f"changed {arm} {key}")
            ck = torch.load(folder/"policy.pt",map_location="cpu",weights_only=True)
            require(ck["spec"] == policy_spec(cache,TASK,arm,0),"policy configuration changed")
            model = build_readout(arm,32,dev)
            model.load_state_dict(ck["state"], strict=True)
            self.models[arm]=(model.eval(),{k:v.to(dev) for k,v in ck["norm"].items()})
            self.weights.append(np.frombuffer(bytes.fromhex(stamp["sha256"]["policy.pt"]),dtype="u1"))
            errors = []
            with np.load(folder/"val.npz") as z:
                for t in (0,8,16):
                    ix, = np.flatnonzero((z["ids"]==[val["seed"],t]).all(1))
                    np.testing.assert_array_equal(z["target"][ix,:,:7],q[t+1:t+1+H,:7])
                    window = [tuple(x[max(0,i)] for x in (q,rgb,pad)) for i in range(t-31,t+1)]
                    y = self.block(arm,val["seed"],t,**pack_history(deque(window)))
                    ref = z["native"][0,ix]
                    error = abs(y-ref)
                    errors.append([float(error[:,:7].max()),float(error[:,7].max()*.04)])
                    np.testing.assert_allclose(y,ref,rtol=.01,atol=.005)
            self.errors.append(errors)
            print("CHECK",arm,errors,flush=True)
        require(len(order)==1,"unmatched minibatch order")

    @torch.inference_mode()
    def block(self, arm, seed, t, state, rgb, touch):
        valid_history(state,rgb,touch)
        model,norm = self.models[arm]
        c = condition(np.stack([sim_state(q) for q in state]))
        x = (torch.as_tensor(c[None],device="cuda")-norm["cm"])/norm["cs"]
        v = torch.as_tensor(rgb,device="cuda").permute(0,1,4,2,3)
        vis = visual_tokens(self.vm, v, np.arange(4)[None])
        tact = tactile_tokens(self.ae,torch.as_tensor(touch,device="cuda"),np.arange(32)[None])
        flow = readout(model,tact.float(),vis)
        eps = noise(0,TASK,seed,t).to("cuda")[None]
        y = sample(flow,x,eps,NFE)*norm["ys"]+norm["ym"]
        return y[0].cpu().numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    models=Policies(a.root)
    if a.check:
        return
    ch=Channel(timeout=2400)
    send(ch,weights=np.stack(models.weights),checks=np.asarray(models.errors))
    next_t={}
    count=0
    while True:
        pkt=receive(ch)
        if not pkt:
            break
        idx,seed,t=map(int,pkt.pop("key"))
        require(set(pkt)=={"state","rgb","touch"} and 0<=idx<len(MODES) and seed in SEEDS
                and t==next_t.get((idx,seed),0) and t<300,"invalid request")
        y=models.block(MODES[idx],seed,t,**pkt)
        require(y.shape==(H,8) and np.isfinite(y).all(),"invalid predictions")
        u=y.copy()
        u[:,7]*=.04
        send(ch,target=u)
        next_t[idx,seed]=t+EXEC
        count+=1
    send(ch,calls=count)
    print("WORKER_COMPLETE",count,flush=True)


if __name__=="__main__":
    main()
