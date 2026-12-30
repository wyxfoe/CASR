"""Single adaptive development key. Native validation only. No command-line hyperparameters."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from adaptive_bank import Bank
from adaptive_check import active
from adaptive_plan import (TM, UNI, FR3, TASKS, authorize, digest, emit, encoded,
                           read, require, sha)
from adaptive_policy import make_policy, velocity, tensor_hashes, physical, check_backbone
from adaptive_probe import PROBE_STEPS, capture_initial, probe
from scripts.casr_st.spec import DIRECT_TEMPORAL, PARENT, cache_root, SAMPLING, config as casr_st_config
from openvitac_fm import ROOT, loss
from recog07_freeze_train_data import atomic
from recog07_freeze_train_resume import lr, schedule, restore_rng, rng_state, check_optimizer

STEPS, BATCH = 8000,128
TAUS = (.1,.5,.9)
HASH_FILES = ("scripts/adaptive_policy.py","scripts/adaptive_bank.py","scripts/adaptive_train.py",
              "scripts/train_policy.py","scripts/train_casr_crossed.py","scripts/openvitac_fm.py",
              "scripts/adaptive_probe.py","scripts/adaptive_sensors.py","tacloop/adaptive_readout.py",
              "scripts/recog07_freeze_train_resume.py","scripts/adaptive_check.py","scripts/adaptive_plan.py")


def put(path,value):
    emit(path,encoded(value))


def save_pt(path,data,replace=False):
    with atomic(path,replace=replace) as f:
        torch.save(data,f)


def norm_to_cpu(bank):
    return {k:v.detach().cpu() for k,v in bank.norm.items()}


def levels(model, bank, rows, step, initial):
    idx=torch.as_tensor(rows,device=bank.device)
    feats=bank.batch(model.mode,idx)
    eps=bank.draw(rows,0)
    return [probe(model,feats,bank.c[idx],bank.x1[idx],eps,tau,ids=bank.ids[rows],
                  step=step,initial=initial,velocity_fn=velocity) for tau in TAUS]


def registration(run, task, mode, seed, bank, model, idx):
    key=authorize(run,task,mode,seed)
    g=run/"control"
    pre=g/f"preflight_{task}.json"
    report=read(pre)
    casr_st=mode in PARENT
    require((report["banks"][SAMPLING[mode]] if casr_st else report["cache_sha256"])==bank.cache_sha and set(report["modes"])==set(PARENT if casr_st else TASKS[task])
            and read(g/"synthetic_gpu.json")["task"]==TM, "missing forward gate")
    hashes=tensor_hashes(model.state_dict())
    if casr_st:
        if DIRECT_TEMPORAL:
            from scripts.casr_direct_temporal.gates import check_initial
        else:
            from scripts.casr_st.gates import check_initial
        check_initial(run, model, seed, bank, hashes, report)
    if seed==0:
        require(report["modes"][mode]["init_sha"]==digest(hashes),"check initialization changed")
    if seed and not DIRECT_TEMPORAL:
        gate=read(g/("expand_"+task+".json"))
        require(gate["task"]==task and gate["engineering_accepted"] and
                gate["protocol_sha256"]==sha(g/"protocol.json"), "missing post-pilot release")
    registration=dict(task=task,mode=mode,seed=seed,run_id=run.name,git=os.environ["CASR_GIT_REVISION"],
            source_manifest=os.environ["CASR_PACKAGE_SHA256"],source_sha256={k:sha(ROOT/k) for k in HASH_FILES},
            protocol_sha256=sha(g/"protocol.json"),plan_key=key,config_hash=key["config_hash"],
            train=bank.nt,val=bank.n-bank.nt,cache_sha256=bank.cache_sha,preflight_sha256=sha(pre),
            split_sha256=bank.manifest["split_sha256"],sensor_sha256=bank.manifest["sensor_sha256"],
            init_sha256=digest(hashes),init_tensors=hashes,stats_sha256=tensor_hashes(bank.norm),
            probes=bank.ids[idx].tolist(),probe_tau=TAUS,probe_steps=PROBE_STEPS,
            params=sum(p.numel() for p in model.parameters()),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
            steps=STEPS,batch=BATCH,rng=[seed+k for k in (1000,2000,3000)],
            optimizer="AdamW, fused, wd=.01, lr=2e-4, warmup=250, cosine floor .05, clip=1",
            precision="BF16 autocast train, FP32 high validation",horizon=16,midpoint=10,draws=4,
            observation="native",cond_dim=bank.c.size(1),site="block1",architecture="adaptive_v1")
    if casr_st:
        if DIRECT_TEMPORAL:
            from scripts.casr_direct_temporal.gates import extra_sources
        else:
            from scripts.casr_st.gates import extra_sources
        registration.update(**casr_st_config(mode),readout=casr_st_config(mode))
        registration["source_sha256"].update(extra_sources())
    return json.loads(encoded(registration))


def run_updates(out, info, bank, model, idx, initial):
    device=bank.device
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    generators=[torch.Generator(device=device).manual_seed(i) for i in info["rng"]]
    order=torch.empty((STEPS,BATCH),dtype=torch.long,device=device)
    eps_hist=torch.empty((STEPS,BATCH,16,8),device=device)
    tau_hist=torch.empty((STEPS,BATCH),device=device)
    checkpoint=out/"resume.pt"
    step=0
    seen={}
    elapsed=0.
    if checkpoint.is_file():
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
        step=ck["step"]
        require(ck["manifest"]==sha(out/"manifest.json") and ck["schedule"]==schedule(step)
                and 0<step<=STEPS, "recovery protocol mismatch")
        model.load_state_dict(ck["state_dict"],strict=True)
        opt.load_state_dict(ck["optimizer"])
        check_optimizer(opt,step)
        restore_rng(ck["rng"],generators)
        for dest,name in ((order,"order"),(eps_hist,"noise"),(tau_hist,"tau")):
            dest[:step].copy_(ck[name])
        seen=ck["activity"]
        elapsed=ck["seconds"]
        del ck
        print("RESUME",step,flush=True)
    else:
        put(out/"probes/step0.json",levels(model,bank,idx,0,initial))
    model.train()
    last=step
    started=time.monotonic()
    accum=torch.zeros((),device=device)
    with (out/"train.jsonl").open("a") as f:
        for k in range(step+1,STEPS+1):
            opt.param_groups[0]["lr"]=lr(k)
            ix=torch.randint(bank.nt,(BATCH,),generator=generators[0],device=device)
            eps=torch.randn((BATCH,16,8),generator=generators[1],device=device)
            tau=torch.rand(BATCH,generator=generators[2],device=device)
            order[k-1].copy_(ix)
            eps_hist[k-1].copy_(eps)
            tau_hist[k-1].copy_(tau)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                flow=velocity(model,bank.batch(model.mode,ix))
                value=loss(flow,bank.c[ix],bank.x1[ix],eps,tau)
            value.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if k in (1,2,3,250,1000,4000,8000):
                seen[str(k)]=active(model)
            opt.step()
            accum.add_(value.detach())
            if k in (1,250) or k%250==0:
                row=dict(step=k,seconds=elapsed+time.monotonic()-started,loss=accum.item()/(k-last),
                         grad=float(grad),lr=lr(k),peak_bytes=torch.cuda.max_memory_allocated())
                log=json.dumps(row,allow_nan=False)
                print(log,file=f,flush=True)
                print(log,flush=True)
                last=k
                accum.zero_()
            if k in PROBE_STEPS:
                put(out/f"probes/step{k}.json",levels(model,bank,idx,k,initial))
            if k==250 or k%1000==0:
                check_optimizer(opt,k)
                state=dict(manifest=sha(out/"manifest.json"),step=k,optimizer=opt.state_dict(),
                           schedule=schedule(k),state_dict=model.state_dict(),rng=rng_state(generators),
                           activity=seen,seconds=elapsed+time.monotonic()-started,order=order[:k].cpu(),
                           noise=eps_hist[:k].cpu(),tau=tau_hist[:k].cpu())
                save_pt(checkpoint,state,replace=True)
                del state
    states=check_optimizer(opt,STEPS)
    torch.cuda.synchronize()
    streams=tensor_hashes(dict(order=order,noise=eps_hist,tau=tau_hist))
    if bank.task==TM and info["seed"]==0:
        from recog07_freeze_train import ORDER_SHA
        require(streams["order"]==ORDER_SHA,"Recog sample order differs")
    if not (out/"order.npy").exists():
        with atomic(out/"order.npy") as f:
            np.save(f,order.cpu().numpy(),allow_pickle=False)
    require(sha(out/"resume.pt") and np.array_equal(np.load(out/"order.npy"),order.cpu().numpy()),"order archive")
    return dict(streams=streams,activity=seen,states=states,seconds=elapsed+time.monotonic()-started)


@torch.inference_mode()
def evaluate(model,bank):
    model.eval()
    # Preserve native keying, physical units and the complete 16-step evaluation.
    draws=[]
    for i in range(bank.nt,bank.n,192):
        s=slice(i,min(i+192,bank.n))
        feat=bank.batch(model.mode,s)
        draws.append(torch.stack([physical(model,bank.norm,feat,bank.state[s],bank.draw(s,j))
                                  for j in range(4)]).cpu().numpy())
    pred=np.concatenate(draws,axis=1)
    target=bank.y[bank.nt:]
    require(pred.shape==(4,len(target),16,8) and np.isfinite(pred).all(),"invalid native prediction")
    return dict(pred=pred,target=target,ids=bank.ids[bank.nt:])


def train(a):
    task,mode,seed,run=a.task,a.mode,a.seed,a.run
    if DIRECT_TEMPORAL:
        from scripts.casr_direct_temporal.engine import execution
        execution(run,task)
        require(mode in PARENT, "wrong temporal key")
    authorize(run,task,mode,seed)
    require(os.environ.get("CASR_LEASE") and os.environ.get("CASR_RUN")==str(run)
            and torch.cuda.device_count()==1,"requires one leased device")
    torch.set_float32_matmul_precision("high")
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device=torch.device("cuda:0")
    out=run/"train"/task/f"{mode}_s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"train.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(not (out/"completed.json").exists(),"finished keys are immutable")
    if (out/"train.jsonl").exists() and not (out/"resume.pt").exists():
        raise RuntimeError("review interrupted optimizer with no snapshot")
    bank=Bank(cache_root(run,mode),task,device,mode=mode)
    model=make_policy(mode,task,seed,device)
    check_backbone(model)
    initial=capture_initial(model)
    rows=bank.probe_indices()
    info=registration(run,task,mode,seed,bank,model,rows)
    (out/"probes").mkdir(exist_ok=True)
    put(out/"manifest.json",info)
    print("TRAIN",task,mode,seed,bank.nt,info["init_sha256"],flush=True)
    audit=run_updates(out,info,bank,model,rows,initial)
    if mode in PARENT:
        if DIRECT_TEMPORAL:
            from scripts.casr_direct_temporal.gates import check_terminal
        else:
            from scripts.casr_st.gates import check_terminal
        check_terminal(run,info,audit)
    payload={k:info[k] for k in ("task","mode","seed","config_hash","git","cache_sha256","sensor_sha256",
                                 "architecture","source_sha256","protocol_sha256","cond_dim")}
    payload.update(step=STEPS,state_dict=model.state_dict(),norm=norm_to_cpu(bank))
    if mode in PARENT:
        payload.update(**casr_st_config(mode),readout=info["readout"])
    if not (out/"model.pt").exists():
        save_pt(out/"model.pt",payload)
    fresh=make_policy(mode,task,seed,device)
    ck=torch.load(out/"model.pt",map_location="cpu",weights_only=True)
    if mode in PARENT:
        require(all(ck[k]==payload[k] for k in payload if k not in ("state_dict","norm")), "ablation ID")
    require(ck["step"]==STEPS and ck["config_hash"]==info["config_hash"] and
            tensor_hashes(ck["state_dict"])==tensor_hashes(model.state_dict()) and
            tensor_hashes(ck["norm"])==info["stats_sha256"],"checkpoint round trip")
    fresh.load_state_dict(ck["state_dict"],strict=True)
    data=evaluate(fresh,bank)
    if not (out/"predictions.npz").exists():
        with atomic(out/"predictions.npz") as f:
            np.savez(f,**data)
    else:
        with np.load(out/"predictions.npz") as old:
            for k,v in data.items():
                np.testing.assert_array_equal(old[k],v)
    mse=np.square(data["pred"].astype("d")-data["target"])
    put(out/"eval_val.json",dict(joint_rmse_mrad=1000*float(np.sqrt(mse[...,:7].mean())),
                                 gripper_rmse=float(np.sqrt(mse[...,7].mean())),
                                 draws=4,windows=len(data["ids"]),action_elements=int(mse.size)))
    files=["model.pt","manifest.json","predictions.npz","train.jsonl","order.npy","resume.pt","eval_val.json"]
    files.extend(f"probes/step{k}.json" for k in PROBE_STEPS)
    receipt={k:info[k] for k in ("task","mode","seed","git","config_hash","cache_sha256","params",
                                  "trainable","train","val","init_sha256","stats_sha256","split_sha256")}
    receipt.update(**audit,steps=STEPS,optimizer_steps=STEPS,windows=STEPS*BATCH,
                   gpu=os.environ["CASR_GPU_UUID"],sha256={k:sha(out/k) for k in files})
    if mode in PARENT:
        receipt.update(**{k:info[k] for k in ("parent_mode","ablation_id","readout","visual_sampling","spatial_rule","protocol_sha256",
                       "source_manifest","source_sha256","sensor_sha256")})
    put(out/"completed.json",receipt)
    print("VERIFIED",task,mode,seed,sha(out/"completed.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--mode",required=True)
    p.add_argument("--seed",type=int,required=True)
    train(p.parse_args())

