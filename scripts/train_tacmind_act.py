"""Offline ACT Tactile development baseline with the benchmark's native model and loss.

Fit the same full, unpadded t..t+15 windows used by the FM pilots. The release recipe
(100 episodes, 50 commands and temporal ensembling) is a different experiment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from action_diagnostics import save_json,save_arrays
from openvitac_fm import digest,scores
from tacmind_features import CAMERAS,H,TASKS,TACTILE,TacMindDataset,check_catalog,stream,windows
from tacmind_rollout import checksum,read,require

RESNET = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
RELEASE = "c32136505ccd13ff919e7bb9623d27617e1466b2"
BATCH = 128


def official(path):
    require((path/"UPSTREAM").read_text().strip()==RELEASE,"unexpected model source")
    require(checksum(Path(torch.hub.get_dir())/"checkpoints/resnet18-f37072fd.pth")==RESNET,
            "missing offline initialization")
    sys.path.insert(0,str(path))
    from policy.adapters import act_tactile
    return act_tactile


def episode(ds,name):
    from tacloop.datasets.tacmind import _h264_rows
    with ds.open_episode(name) as ep:
        n = len(ep.demo["actions"])
        frames = slice(0,n)
        views = {k:_h264_rows(ep.demo["obs"][k],slice(0,n-H+1)) for k in CAMERAS+TACTILE}
        return ep.proprio(frames),ep.action(frames),views


def reference(root,task,seed):
    run = ("caps" if task.startswith("recog") else "pilot")+("01" if seed==0 else "12")
    return root/"policy"/run/task/f"vision_s{seed}"


def observations(root,task,api,dev):
    table = check_catalog(root,task)
    folder = root/"hdf5"/task/"episodes"
    groups = table["split"]
    train = groups["train"]
    names = train+groups["val"]
    ds = TacMindDataset(folder,cam_size=None)
    require(ds.episode_splits()["train"]==tuple(train),"train order mismatch")
    n = sum(table["frames"][k] for k in ("train","val"))-(H-1)*len(names)
    arrays,images,ids,labels = {},{},[],[]
    pos = nt = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j,(x,u,views) in enumerate(stream(pool,lambda name:episode(ds,name),names)):
            c,y = windows(x,u)
            labels.append((c[:,:9],y))
            if j<len(train):
                arrays[j] = dict(state=x,action=u)
                nt+=len(c)
            else:
                seed = int(names[j].split("/")[-1])
                ids.extend((seed,t) for t in range(len(c)))
            for key,obs in (("vision",CAMERAS),("touch",TACTILE)):
                pixels = np.stack([views[k] for k in obs],axis=1)
                if key not in images:
                    images[key] = torch.empty((n,*pixels.shape[1:]),device=dev,dtype=torch.uint8)
                images[key][pos:pos+len(c)].copy_(torch.from_numpy(pixels))
            pos += len(c)
            if (j+1)%20==0:
                print(task,"decoded",j+1,pos,flush=True)
    require(pos==n and len(ids)==n-nt,"miscounted windows")
    stats = api.statistics(SimpleNamespace(arrays=arrays))
    state,targets = map(np.concatenate,zip(*labels))
    with np.load(reference(root,task,0)/"val.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        np.testing.assert_array_equal(f["target"],targets[nt:])
    def standardized(data,name):
        return torch.as_tensor((data-stats[name+"_mean"])/stats[name+"_std"],device=dev)
    return dict(n=n,nt=nt,images=images,stats=stats,ids=np.asarray(ids),target=targets[nt:],
                state=standardized(state,"state"),action=standardized(targets,"action"),
                padding=torch.zeros((n,H),device=dev,dtype=torch.bool),split=table["split_sha256"])


def batch(data,i):
    return (data["state"][i],data["images"]["vision"][i],data["images"]["touch"][i],
            data["action"][i],data["padding"][i])


@torch.inference_mode()
def validation(net,api,bank,dev,path):
    net.eval()
    chunks = []
    for i in torch.arange(bank["nt"],bank["n"],device=dev).split(64):
        x,v,z,_,_ = api.prepare_batch(batch(bank,i),str(dev))
        value,_,_ = net(x,v,z)
        chunks.append(value.cpu().numpy())
    stats = bank["stats"]
    pred = np.concatenate(chunks)*stats["action_std"]+stats["action_mean"]
    require(pred.shape==bank["target"].shape and np.isfinite(pred).all(),"invalid ACT output")
    result = scores(pred,bank["target"])
    save_arrays(path/"val.npz",ids=bank["ids"],target=bank["target"],native=pred)
    save_json(path/"eval_val.json",dict(native=result))
    save_json(path/"metrics_dim.json",dict(native=result["per_dim"]))
    return result["joint"]["chunk"]*1000


def train(args,seed,api,bank,dev):
    from safetensors.torch import save_model
    cfg = dict(policy_type="act_tactile",seed=seed,chunk_size=H,batch_size=BATCH,steps=args.steps,
               learning_rate=1e-5,model=dict(vectorize_backbones=True,fast_attention=True),
               fused_adamw=True,compute_precision="bf16",device=str(dev),action_space="joint",
               n_action_steps=4,temporal_ensemble_coeff=None,action_offset=0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = api.initialize_model(cfg)
    path = args.out/args.task/f"act_tactile_s{seed}"
    path.mkdir(parents=True,exist_ok=False)
    manifest = dict(task=args.task,config=cfg,config_sha256=digest(cfg),git=os.environ["CASR_GIT_REVISION"],
                    adapter=RELEASE,imagenet=RESNET,seed=seed,source=checksum(__file__),
                    split_sha256=bank["split"],params=sum(p.numel() for p in model.parameters()),
                    train=bank["nt"],val=len(bank["ids"]),device=torch.cuda.get_device_name(dev),
                    sample="same full windows and order as FM, seed+1000, no padding",
                    inference="deterministic zero ACT latent, current raw RGB and both GSmini images",
                    scope="development only, native model and objective with matched data and update budget")
    save_json(path/"manifest.json",manifest)
    model.train()
    optimizer = api.make_optimizer(model,cfg)
    generator = torch.Generator(device=dev).manual_seed(seed+1000)
    order = hashlib.sha256()
    start = time.monotonic()
    print("TRAIN",path,"frames",bank["nt"],"parameters",manifest["params"],flush=True)
    with (path/"progress.jsonl").open("x") as log:
        for step in range(1,args.steps+1):
            ix = torch.randint(bank["nt"],(BATCH,),generator=generator,device=dev)
            order.update(ix.cpu().numpy().astype("<i8").tobytes())
            optimizer.zero_grad(set_to_none=True)
            loss = api.batch_loss(model,batch(bank,ix),cfg)
            loss.backward()
            optimizer.step()
            if step in (1,10,args.steps) or step%250==0:
                row = dict(step=step,loss=float(loss.detach()),seconds=round(time.monotonic()-start,2))
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                print(row,flush=True)
    if args.steps==8000:
        require(order.hexdigest()==read(reference(args.root,args.task,seed)/"completed.json")["order_sha256"],
                "training order differs from FM")
    save_model(model,str(path/"model.safetensors"))
    save_arrays(path/"normalization.npz",**bank["stats"])
    score = validation(model,api,bank,dev,path)
    stamp = dict(order_sha256=order.hexdigest(),seconds=time.monotonic()-start,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 sha256={f.name:checksum(f) for f in path.iterdir() if f.is_file()})
    save_json(path/"completed.json",stamp)
    print("RESULT",path,score,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--steps",type=int,default=8000,choices=(10,8000))
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    api = official(a.source)
    dev = torch.device("cuda:0")
    bank = observations(a.root,a.task,api,dev)
    for seed in a.seeds:
        train(a,seed,api,bank,dev)


if __name__=="__main__":
    main()
