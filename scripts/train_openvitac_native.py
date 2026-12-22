"""OpenViTac commanded-action pilot. The public measured-state experiments remain separate."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from collect_openvitac_native import TASKS,protocol,validate
from openvitac_fm import ROOT,condition,digest,loss,sample,scores,sha,statistics
from openvitac_policy import sim_state
from openvitac_readout import build_readout
from tacmind_features import H,MODES,calibrate,encoders,frames,history,jepa_sha,require,stream,tactile_tokens,visual_tokens
from tacmind_rollout import checksum,read
from train_casr_crossed import sources
from train_tacmind import noise,readout

TOK = ROOT/"runs/tactile_ae_v3.pt"
SEEDS = (0,1,2)
DRAWS = 4
BATCH = 128
STEPS = 8000
EXEC = 8
NFE = 10


def code():
    keys = ("train_openvitac_native","collect_openvitac_native","openvitac_policy","tacmind_features",
            "train_tacmind","openvitac_transfer")
    return {**sources(),**{f"scripts/{k}.py":sha(ROOT/f"scripts/{k}.py") for k in keys}}


def native_windows(state,target):
    n = len(state)
    require(state.shape==target.shape==(n,8) and n>=H,"bad state or target shape")
    t = np.arange(n-H+1)
    x = np.stack([sim_state(row) for row in state])
    y = np.asarray(target,dtype="f").copy()
    y[:,7] /= .04
    return condition(x[history(t,9)]),y[t[:,None]+np.arange(H)]


def verify(root,task):
    folder = root/task
    spec = protocol(task)
    require(read(folder/"manifest.json")==spec,"incorrect native collection protocol")
    entries = read(folder/"complete.json")
    names = spec["split"]["train"]+spec["split"]["val"]
    require(set(entries)==set(names) and len(names)==18,"incomplete native collection")
    for name in names:
        row = entries[name]
        require(row==read(folder/(name+".json")) and row["success"] and row["seed"]==spec["seeds"][name]
                and row["sha256"]==checksum(folder/(name+".npz")),"changed demonstration")
    return spec,entries,names


def episode(folder,name):
    with np.load(folder/(name+".npz")) as f:
        d = dict(f)
    validate(d)
    return d


@torch.inference_mode()
def prepare(root,cache,task,dev):
    spec,entries,names = verify(root,task)
    dst = cache/task
    dst.mkdir(exist_ok=False,parents=True)
    train = spec["split"]["train"]
    raw = []
    for key in train:
        with np.load(root/task/(key+".npz")) as f:
            raw.append(f["touch"])
    raw = np.concatenate(raw).astype("f")/255
    rest = raw.mean(0,dtype="d").astype("f")
    scale = max(float((raw-rest).std()),1e-5)
    vm,ae = encoders(TOK,dev)
    calibrate(ae,rest,scale)
    save_arrays(dst/"sensor.npz",rest=rest,scale=scale)
    files = {"sensor.npz":sha(dst/"sensor.npz")}
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = stream(pool,lambda k:episode(root/task,k),names)
        for key,d in zip(names,rows):
            c,y = native_windows(d["state"],d["target"])
            require(len(c)==entries[key]["frames"]-H+1,"misaligned episode")
            rgb = torch.as_tensor(d["video"],device=dev).permute(0,1,4,2,3)
            pad = torch.as_tensor(d["touch"],device=dev)
            batches = [np.arange(i,min(i+24,len(c))) for i in range(0,len(c),24)]
            video = np.concatenate([visual_tokens(vm,rgb,frames(t)).cpu().numpy() for t in batches])
            touch = np.concatenate([tactile_tokens(ae,pad,history(t)).cpu().numpy() for t in batches])
            require(video.shape==(len(c),64,1024) and touch.shape==(len(c),16,512)
                    and all(np.isfinite(x).all() for x in (c,y,video,touch)),"missing tokens")
            path = dst/(key+".npz")
            with path.open("xb") as f:
                np.savez(f,cond=c,target=y,video=video,touch=touch)
            files[path.name] = checksum(path)
            print("ENCODED",key,len(c),flush=True)
    meta = dict(collection=checksum(root/task/"complete.json"),spec=spec,files=files,
                source=code(),tok=checksum(TOK),jepa=jepa_sha(),names=names)
    save_json(dst/"complete.json",meta)
    print("PREPARED",task,len(names),flush=True)


def probes(c,y,n):
    norm = statistics(c[:n],y[:n])
    x = (c.astype("d")-norm["cm"])/norm["cs"]
    x = np.column_stack([x,np.ones(len(x))])
    reg = np.eye(x.shape[1])
    reg[-1,-1] = 0.
    coef = np.linalg.solve(x[:n].T@x[:n]+reg,x[:n].T@y[:n].reshape(n,-1))
    return dict(hold_state=c[n:,None,:8].repeat(H,axis=1),
                ridge=(x[n:]@coef).reshape(-1,H,8).astype("f"))


def load(cache,task,dev):
    folder = cache/task
    meta = read(folder/"complete.json")
    spec = protocol(task)
    names = spec["split"]["train"]+spec["split"]["val"]
    require(meta["source"]==code() and meta["spec"]==spec and meta["names"]==names and
            meta["tok"]==checksum(TOK) and meta["jepa"]==jepa_sha(),"unexpected cache")
    for name,h in meta["files"].items():
        require(checksum(folder/name)==h,f"changed cached file {name}")
    rows,ids = [],[]
    n = 0
    for name in names:
        with np.load(folder/(name+".npz")) as f:
            rows.append(dict(f))
        m = len(rows[-1]["cond"])
        if name in spec["split"]["train"]:
            n += m
        else:
            ids.extend((spec["seeds"][name],i) for i in range(m))
    c,y = [np.concatenate([r[k] for r in rows]) for k in ("cond","target")]
    stats = statistics(c[:n],y[:n])
    norm = {k:torch.as_tensor(x,device=dev) for k,x in stats.items()}
    features = {k:torch.as_tensor(np.concatenate([r[k] for r in rows]),device=dev)
                for k in ("video","touch")}
    ref = dict(ids=np.array(ids),target=y[n:],**probes(c,y,n))
    eps = torch.stack([torch.stack([noise(s,task,*key) for key in ids]) for s in range(DRAWS)]).to(dev)
    return dict(n=n,ref=ref,norm=norm,c=(torch.as_tensor(c,device=dev)-norm["cm"])/norm["cs"],
                y=(torch.as_tensor(y[:n],device=dev)-norm["ym"])/norm["ys"],eps=eps,**features)


def config(task,mode,seed):
    return dict(task=task,mode=mode,seed=seed,horizon=H,steps=STEPS,batch=BATCH,lr=2e-4,
                condition_dim=32,history=32,video_offsets=[-6,-4,-2,0],draws=DRAWS,
                site="block1",action_offset=0,execution=EXEC,midpoint=NFE,
                command="end of current 60 Hz interval, arm in rad, mean finger position divided by .04 m")


def policy_spec(cache,task,mode,seed):
    meta = read(cache/task/"complete.json")
    cfg = config(task,mode,seed)
    return dict(config=cfg,config_sha256=digest(cfg),source=code(),origin=meta["collection"],
                cache=sha(cache/task/"complete.json"),jepa=meta["jepa"],tok=meta["tok"],
                sensor=meta["files"]["sensor.npz"],split=digest(protocol(task)))


@torch.inference_mode()
def evaluate(model,b,out):
    model.eval()
    blocks = []
    norm = b["norm"]
    for ix in torch.arange(b["n"],len(b["c"]),device=b["c"].device).split(192):
        flow = readout(model,b["touch"][ix].float(),b["video"][ix])
        chunks = torch.stack([sample(flow,b["c"][ix],z[ix-b["n"]],NFE) for z in b["eps"]])
        blocks.append((chunks*norm["ys"]+norm["ym"]).cpu().numpy())
    pred = np.concatenate(blocks,axis=1)
    ref = b["ref"]
    save_arrays(out/"val.npz",native=pred,**ref)
    metrics = {key:scores(x,ref["target"]) for key,x in
               (("native",pred),("hold_state",ref["hold_state"]),("ridge",ref["ridge"]))}
    save_json(out/"eval_val.json",metrics)
    save_json(out/"metrics_dim.json",{k:v["per_dim"] for k,v in metrics.items()})
    return [round(x["joint"]["chunk"]*1e3,4) for x in metrics.values()]


def train(args,b,seed,dev):
    task,mode = args.task,args.mode
    spec = policy_spec(args.cache,task,mode,seed)
    out = args.out/task/f"{mode}_s{seed}"
    out.mkdir(exist_ok=False,parents=True)
    start = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_readout(mode,32,dev)
    plan = dict(**spec,git=os.environ["CASR_GIT_REVISION"],device=torch.cuda.get_device_name(dev),
                params=sum(x.numel() for x in model.parameters()),train=b["n"],val=len(b["ref"]["ids"]))
    save_json(out/"manifest.json",plan)
    opt = torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    gen = [torch.Generator(device=dev).manual_seed(seed+k) for k in (1000,2000,3000)]
    model.train()
    order = hashlib.sha256()
    total = torch.zeros((),device=dev)
    with (out/"progress.jsonl").open("x") as f:
        for step in range(1,STEPS+1):
            frac = max(0,(step-250)/(STEPS-250))
            opt.param_groups[0]["lr"] = 2e-4*min(1,step/250)*(.05+.95*(1+math.cos(math.pi*frac))/2)
            ix = torch.randint(b["n"],(BATCH,),generator=gen[0],device=dev)
            z = torch.randn(BATCH,H,8,generator=gen[1],device=dev)
            tau = torch.rand(BATCH,generator=gen[2],device=dev)
            order.update(ix.cpu().numpy().astype("<i8").tobytes())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                flow = readout(model,b["touch"][ix].float(),b["video"][ix])
                value = loss(flow,b["c"][ix],b["y"][ix],z,tau)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total += value.detach()
            if step%500==0:
                row = dict(step=step,loss=total.item()/500,seconds=round(time.monotonic()-start,2))
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(task,mode,seed,row,flush=True)
                total.zero_()
    with (out/"policy.pt").open("xb") as f:
        torch.save(dict(state=model.state_dict(),norm={k:v.cpu() for k,v in b["norm"].items()},
                        spec=spec),f)
    result = evaluate(model,b,out)
    save_json(out/"completed.json",dict(seconds=time.monotonic()-start,order=order.hexdigest(),
              sha256={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("RESULT",task,mode,seed,"native hold_state ridge mrad",result,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    if args.mode is None:
        prepare(args.root,args.cache,args.task,dev)
    else:
        bank = load(args.cache,args.task,dev)
        for seed in SEEDS:
            train(args,bank,seed,dev)


if __name__=="__main__":
    main()
