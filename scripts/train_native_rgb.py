"""LeRobot ACT / Diffusion Policy on OpenViTac commands or UniVTAC clean51.

Preserve the proven TacMind RGB entry and its SHA. Reuse its networks, optimizer
settings, input statistics, DDIM schedule and padding convention. A DP chunk
contains one past target, so the eight executed targets are indices 1 through 8.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from collect_openvitac_native import protocol
from openvitac_fm import digest
from openvitac_policy import sim_state
from tacmind_rollout import checksum,read,require
from train_rgb_baseline import (ARM,BATCH,H,KEYS,RESNET,batch,network,observation,
                                offsets,predict,sample_seed,statistics)
from univtac_data import TASK as UNI, EXEC

OPTIONS = ("weight_classification","hardness_classification",UNI)
STEPS = 8000


def paths(root, task):
    if task == UNI:
        return root/"unidev01",root/"unidev01"/"policy"/task/"vision_s0"
    require(task in OPTIONS,"unexpected task")
    return root/"native/stage01/record"/task,root/"policy"/"stage01"/task/"vision_s0"


def source(folder, task):
    if task == UNI:
        import univtac_data as uni
        s = uni.protocol(folder)
        return s,s["train"],s["val"],s["files"]
    spec=protocol(task)
    require(read(folder/"manifest.json")==spec,"protocol mismatch")
    tr,va = (spec["split"][k] for k in ("train","val"))
    files=read(folder/"complete.json")
    require(set(files)==set(tr+va),"incomplete recordings")
    return spec,tr,va,files


def inputs(folder,task,spec,files,name):
    record=files[name]
    if task==UNI:
        import univtac_data as uni
        q,rgb,_=uni.episode(folder,record)
        x,y=uni.aligned(q)
        rgb=rgb[:-1]
    else:
        path=folder/(name+".npz")
        require(checksum(path)==record["sha256"] and read(folder/(name+".json"))==record
                and record["success"] and record["seed"]==spec["seeds"][name],"incorrect demonstration")
        with np.load(path) as f:
            x,y,rgb=f["state"],f["target"],f["video"]
            np.testing.assert_array_equal(y,f["commands"][f["ticks"][:,1]-1])
    state=np.stack([sim_state(s) for s in x])
    y=y.astype("f",copy=True)
    y[:,7]/=.04
    require(state.shape==y.shape==(len(rgb),8) and rgb.dtype==np.uint8 and
            rgb.shape[1:]==(2,256,256,3) and np.isfinite(y).all(),"input contract")
    return state,y,rgb


def load_bank(root,task,dev):
    folder,ref=paths(root,task)
    spec,train,val,files=source(folder,task)
    require(len(train)==16 and len(val)==2,"regressed to a different development cohort")
    xtr,ytr,images,state,label,prev,ids=[],[],[],[],[],[],[]
    pos=nt=0
    for name in train+val:
        x,y,rgb=inputs(folder,task,spec,files,name)
        t,before,index=offsets(len(y))
        images.append(torch.as_tensor(rgb[:len(t)],device=dev))
        state.append(x[t])
        label.append(y[index])
        prev.append(pos+before)
        pos+=len(t)
        if name in train:
            nt=pos
            xtr.append(x)
            ytr.append(y)
        else:
            ids.extend((files[name]["seed"],int(i)) for i in t)
    targets=np.concatenate(label)
    stamp=read(ref/"completed.json")
    require(checksum(ref/"val.npz")==stamp["sha256"]["val.npz"],"FM reference changed")
    with np.load(ref/"val.npz") as f:
        np.testing.assert_array_equal(ids,f["ids"])
        np.testing.assert_array_equal(targets[nt:],f["target"])
    return dict(n=pos,nt=nt,images=torch.cat(images),state=torch.as_tensor(np.concatenate(state),device=dev),
                target=torch.as_tensor(targets,device=dev),prev=torch.as_tensor(np.concatenate(prev),device=dev),
                stats=statistics(xtr,ytr),ids=np.asarray(ids),split=digest(spec),reference=stamp["order"],
                hashes={k:v["sha256"] for k,v in files.items()})


def build(arm,stats=None,training=False):
    net=network(arm,(256,256),8,stats,training=training)
    net.config.n_action_steps=EXEC
    if arm=="diffusion":
        require(net.diffusion.config.n_action_steps==EXEC,"DP action prefix did not propagate")
    net.reset()
    return net


def deploy_inputs(arm,state,rgb,device):
    # These are adjacent 60 Hz frames from one trajectory only.
    require(state.shape==(2,8) and rgb.shape==(2,2,256,256,3) and rgb.dtype==np.uint8,"online inputs")
    x=np.stack([sim_state(q) for q in state])
    if arm=="act":
        x,rgb=x[-1],rgb[-1]
    return observation(torch.as_tensor(x[None],device=device),torch.as_tensor(rgb[None],device=device))


@torch.inference_mode()
def block(net,arm,data):
    net.eval()
    keys=net.normalize_inputs({k:v for k,v in data.items() if k.startswith("observation")})
    views=[keys[k] for k in KEYS]
    if arm=="act":
        keys["observation.images"]=views
        u=net.model(keys)[0]
    else:
        keys["observation.images"]=torch.stack(views,dim=-4)
        cond=net.diffusion._prepare_global_conditioning(keys)
        u=net.diffusion.conditional_sample(len(views[0]),global_cond=cond)
    require(u.shape[1:]==(H,8),"prediction layout")
    return net.unnormalize_outputs({"action":u})["action"]


def executed(x,arm):
    t=int(arm=="diffusion")
    return x[...,t:t+EXEC,:]


@torch.inference_mode()
def validate(net,bank,task,arm,folder,dev):
    chunks=[]
    for ix in torch.arange(bank["nt"],bank["n"],device=dev).split(64):
        torch.manual_seed(sample_seed(task,*bank["ids"][int(ix[0])-bank["nt"]]))
        chunks.append(executed(block(net,arm,batch(bank,arm,ix)),arm).cpu().numpy())
    pred=np.concatenate(chunks)
    y=bank["target"][bank["nt"]:,:EXEC].cpu().numpy()
    require(pred.shape==y.shape and np.isfinite(pred).all(),"validation")
    single=[]
    for i in (0,1,8):
        sample=batch(bank,arm,torch.tensor([bank["nt"]+i],device=dev))
        seed=sample_seed(task,*bank["ids"][i])
        torch.manual_seed(seed)
        u=block(net,arm,sample)
        torch.manual_seed(seed)
        if arm=="act":
            native=predict(net,arm,sample)
        else:
            keys=net.normalize_inputs({k:v for k,v in sample.items() if k.startswith("observation")})
            keys["observation.images"]=torch.stack([keys[k] for k in KEYS],dim=-4)
            native=net.unnormalize_outputs({"action":net.diffusion.generate_actions(keys)})["action"]
        torch.testing.assert_close(executed(u,arm)[:,:native.shape[1]],native)
        single.append(u[0].cpu().numpy())
    save_arrays(folder/"val.npz",ids=bank["ids"],target=y,native=pred,singleton=np.stack(single))
    save_json(folder/"eval_val.json",dict(n=len(y),prefix=EXEC,
              joint_mrad=float(np.sqrt(np.mean((y[...,:7]-pred[...,:7])**2))*1000),
              gripper_rmse=float(np.sqrt(np.mean((y[...,7]-pred[...,7])**2)))))


def train(root, out, task, arm, steps):
    from safetensors.torch import save_model
    from diffusers.optimization import get_cosine_schedule_with_warmup
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda:0")
    bank = load_bank(root, task, dev)
    folder = out / task / (arm + "_s0")
    folder.mkdir(parents=True, exist_ok=False)
    net = build(arm, bank["stats"], training=True)
    require(H==16 and BATCH==128 and EXEC==8, "incompatible native budget")
    cfg = net.config
    dp = arm == "diffusion"
    optim = torch.optim.AdamW(net.get_optim_params(), lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay,
                             betas=cfg.optimizer_betas if dp else (.9, .999), fused=True)
    if dp:
        sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=500, num_training_steps=steps)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
    info = dict(task=task, seed=0, policy=arm, git=os.environ["CASR_GIT_REVISION"],
                source=checksum(__file__), archive=os.environ["CASR_ARCHIVE"], lerobot=checksum(inspect.getfile(type(net))),
                split_sha256=bank["split"], train=bank["nt"], val=len(bank["ids"]),
                params=sum(p.numel() for p in net.parameters()), device=torch.cuda.get_device_name(dev),
                pretrained=None if dp else RESNET, observation="head+wrist RGB 256, joint_pos 8",
                data=bank["hashes"], shared=checksum(Path(__file__).with_name("train_rgb_baseline.py")),
                config=dict(batch=BATCH, steps=steps, action_offset=int(task==UNI), n_obs_steps=cfg.n_obs_steps,
                            horizon=H, prefix=EXEC, prefix_start=int(dp), lr=cfg.optimizer_lr, precision="bf16", seed=0,
                            sampling="DDIM20" if dp else "zero latent", temporal_ensemble=False,
                            ema="min(0.9999,1-(1+n)^-0.75)" if dp else None),
                scope="matched development budget. No augmentations. No official test rows.")
    info["config_sha256"]=digest(info["config"])
    save_json(folder / "manifest.json", info)
    cfg.save_pretrained(folder)
    start = time.monotonic()
    generator = torch.Generator(device=dev).manual_seed(1000)
    order = hashlib.sha256()
    net.train()
    with (folder / "progress.jsonl").open("x") as log:
        for step in range(1, steps+1):
            idx = torch.randint(bank["nt"], (BATCH,), generator=generator, device=dev)
            order.update(idx.cpu().numpy().astype("<i8").tobytes())
            data = batch(bank, arm, idx)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = net(data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
            optim.step()
            if dp:
                sched.step()
                with torch.no_grad():
                    decay = min(.9999, 1-step**(-.75))
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1-decay)
            if step in (1, 10, steps) or step % 250 == 0:
                entry = dict(step=step, loss=float(loss.detach()), seconds=round(time.monotonic()-start, 2),
                             peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
                print(entry, flush=True)
    if steps == 8000:
        require(order.hexdigest() == bank["reference"], "different train windows")
    model = ema if dp else net
    save_model(model, str(folder / "model.safetensors"))
    validate(model, bank, task, arm, folder, dev)
    record = dict(steps=steps, order_sha256=order.hexdigest(), seconds=time.monotonic()-start,
                  sha256={f.name: checksum(f) for f in folder.iterdir() if f.is_file()})
    save_json(folder / "completed.json", record)
    print("FINISHED", task, arm, steps, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=OPTIONS, required=True)
    p.add_argument("--policy", choices=ARM, required=True)
    p.add_argument("--steps", type=int, choices=[STEPS], default=8000)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    train(args.root, args.out, args.task, args.policy, args.steps)
