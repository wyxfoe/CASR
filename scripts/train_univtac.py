"""Train the existing seed-zero FM quartet with the UniVTAC Isaac 5.1 qpos convention."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from openvitac_fm import condition, digest, loss, sample, statistics
from openvitac_readout import build_readout
from tacmind_features import (calibrate, encoders, frames, history, jepa_sha,
                              tactile_tokens, visual_tokens)
from tacmind_rollout import checksum, read, require
from train_openvitac_native import (BATCH, DRAWS, NFE, STEPS, TOK, code,
                                    native_windows, probes, evaluate)
from train_tacmind import noise, readout
from univtac_data import TASK, EXEC, H, MODES, SEEDS, REV, aligned, episode, protocol


def fingerprints():
    return {**code(), **{key:checksum(Path(__file__).with_name(key))
                          for key in ("train_univtac.py","univtac_data.py")}}


@torch.inference_mode()
def prepare(root, cache, dev):
    spec=protocol(root)
    names=spec["train"]+spec["val"]
    cache.mkdir(exist_ok=True,parents=True)
    source = dict(spec=spec,source=fingerprints(),tok=checksum(TOK),jepa=jepa_sha(),
                  official=REV,git=os.environ["CASR_GIT_REVISION"])
    if (cache/"complete.json").is_file():
        existing=read(cache/"complete.json")
        require(all(existing[k]==v for k,v in source.items() if k!="git"),"different data or code")
        for key,value in existing["files"].items():
            require(checksum(cache/key)==value,"stale feature cache")
        return
    if (cache/"plan.json").is_file():
        require(source==read(cache/"plan.json"),"different unfinished plan")
    else:
        save_json(cache/"plan.json",source)
    values={k:episode(root,spec["files"][k]) for k in names}
    raw=np.concatenate([values[k][2] for k in spec["train"]]).astype("f")/255
    rest=raw.mean(0,dtype="d").astype("f")
    scale=max(float((raw-rest).std()),1e-5)
    vm,ae=encoders(TOK,dev)
    calibrate(ae,rest,scale)
    if not (cache/"sensor.npz").is_file():
        save_arrays(cache/"sensor.npz",rest=rest,scale=scale)
    else:
        with np.load(cache/"sensor.npz") as previous:
            np.testing.assert_array_equal(previous["rest"],rest)
            require(float(previous["scale"])==scale,"different sensor standardization")
    files={"sensor.npz":checksum(cache/"sensor.npz")}
    for k,(q,rgb,pad) in values.items():
        c,y=native_windows(*aligned(q))
        require(len(c)==len(q)-H,"shifted observation count")
        np.testing.assert_array_equal(y[:,0,:7],q[1:len(c)+1,:7])
        np.testing.assert_allclose(y[:,0,7]*.04,q[1:len(c)+1,7],atol=1e-8)
        path=cache/(k+".npz")
        if not path.exists():
            r=torch.as_tensor(rgb,device=dev).permute(0,1,4,2,3)
            z=torch.as_tensor(pad,device=dev)
            groups=[np.arange(i,min(len(c),i+24)) for i in range(0,len(c),24)]
            v=np.concatenate([visual_tokens(vm,r,frames(i)).cpu().numpy() for i in groups])
            p=np.concatenate([tactile_tokens(ae,z,history(i)).cpu().numpy() for i in groups])
            tmp=path.with_suffix(".tmp."+str(os.getpid()))
            save_arrays(tmp,cond=c,target=y,video=v,touch=p)
            tmp.rename(path)
        with np.load(path) as f:
            np.testing.assert_array_equal(c,f["cond"])
            np.testing.assert_array_equal(y,f["target"])
            require(f["video"].shape==(len(c),64,1024) and f["touch"].shape==(len(c),16,512)
                    and all(np.isfinite(v).all() for v in f.values()),"bad features")
        files[path.name]=checksum(path)
        print("ENCODED",k,len(c),flush=True)
    save_json(cache/"complete.json",dict(**source,files=files))
    print("PREPARED",TASK,len(values),flush=True)


def load(cache,dev):
    task=TASK
    meta=read(cache/"complete.json")
    spec=meta["spec"]
    names=spec["train"]+spec["val"]
    require(meta["source"]==fingerprints() and meta["tok"]==checksum(TOK) and
            meta["jepa"]==jepa_sha(),"different online sources")
    folder=cache
    for name,h in meta["files"].items():
        require(checksum(folder/name)==h,f"changed cached file {name}")
    rows,ids = [],[]
    n = 0
    for name in names:
        with np.load(folder/(name+".npz")) as f:
            rows.append(dict(f))
        m = len(rows[-1]["cond"])
        if name in spec["train"]:
            n += m
        else:
            ids.extend((spec["files"][name]["seed"],i) for i in range(m))
    c,y = [np.concatenate([r[k] for r in rows]) for k in ("cond","target")]
    stats = statistics(c[:n],y[:n])
    norm = {k:torch.as_tensor(x,device=dev) for k,x in stats.items()}
    features = {k:torch.as_tensor(np.concatenate([r[k] for r in rows]),device=dev)
                for k in ("video","touch")}
    ref = dict(ids=np.array(ids),target=y[n:],**probes(c,y,n))
    eps = torch.stack([torch.stack([noise(s,task,*key) for key in ids]) for s in range(DRAWS)]).to(dev)
    return dict(n=n,ref=ref,norm=norm,c=(torch.as_tensor(c,device=dev)-norm["cm"])/norm["cs"],
                y=(torch.as_tensor(y[:n],device=dev)-norm["ym"])/norm["ys"],eps=eps,**features)



def policy_spec(cache,task,mode,seed):
    meta=read(cache/"complete.json")
    cfg=dict(task=task,mode=mode,seed=seed,horizon=H,steps=STEPS,batch=BATCH,lr=2e-4,
             condition_dim=32,history=32,video_offsets=[-6,-4,-2,0],draws=DRAWS,
             site="block1",action_offset=1,execution=EXEC,midpoint=NFE,eval_hz=60,
             command="measured q[t+1,:8], first finger position divided by .04 m",
             control="qpos, force=False, 120 Hz physical, 60 Hz control",scenes=list(SEEDS))
    return dict(config=cfg,config_sha256=digest(cfg),source=fingerprints(),official=REV,
                cache=checksum(cache/"complete.json"),jepa=meta["jepa"],tok=meta["tok"],
                sensor=meta["files"]["sensor.npz"],split=digest(meta["spec"]))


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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--mode",choices=MODES)
    args=p.parse_args()
    args.task=TASK
    args.cache=args.root/"cache"/TASK
    args.out=args.root/"policy"
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev=torch.device("cuda:0")
    torch.cuda.set_device(dev)
    if args.mode is None:
        prepare(args.root,args.cache,dev)
    else:
        train(args,load(args.cache,dev),0,dev)


if __name__=="__main__":
    main()
