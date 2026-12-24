"""Prepare FR3 ACT batches and verify a CPU forward pass. No training or robot I/O."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from zipfile import ZipFile
import inspect

import numpy as np
import torch

from fr3_subtasks import TASKS,ROOT,archive_signature,read_index,layout,sha,write
from tacmind_rollout import require
sys.path.insert(0,str(ROOT))
from tacloop.data import _FrameReader
from train_rgb_baseline import network,observation,statistics,KEYS


def rows(root,index,task,subset):
    require(task in ("draw","dispense") and subset in ("train","val"),"development data only")
    for ep in index["split"][subset]:
        r=index["records"][ep]
        times=layout(r)
        times=times[times[:,0]==TASKS.index(task),1]
        if not len(times):
            continue
        path=root/(ep+".npz")
        require(r["split"]==subset and archive_signature(path)==r["archive"],"unexpected source")
        with np.load(path) as z:
            yield ep,times,z["state"][times],z["action"][times[:,None]+np.arange(1,17)]


def check_task(cache,index,task):
    state,action=[],[]
    for _,_,x,y in rows(cache,index,task,"train"):
        state.append(x)
        action.append(y.reshape(-1,8))
    n=sum(len(x) for x in state)
    require(n==index["totals"]["train"][task]["windows"],"split mismatch")
    stats=statistics(state,action)
    net=network("act",(256,256),8,stats,training=False,device="cpu")
    net.eval()
    ep,t,x,y=next(rows(cache,index,task,"val"))
    path=cache/(ep+".npz")
    with ZipFile(path) as source,source.open("cams.npy") as stream:
        reader=_FrameReader(stream)
        images=np.stack([reader.read(i,i+1)[0] for i in t[:2]])
    data=observation(torch.from_numpy(x[:2]),torch.as_tensor(images))
    data["action"]=torch.as_tensor(y[:2])
    data["action_is_pad"]=torch.zeros(2,16,dtype=torch.bool)
    loss,_=net(data)
    own=net.normalize_inputs({k:v for k,v in data.items() if k.startswith("observation.")})
    own["observation.images"]=[own[k] for k in KEYS]
    response=net.unnormalize_outputs({"action":net.model(own)[0]})["action"]
    require(response.shape==(2,16,8) and torch.isfinite(loss).item() and torch.isfinite(response).all().item(),
            "ACT failed shape or numeric validation")
    return dict(task=task,train_windows=n,val_example=ep,t=t[:2].tolist(),shape=list(response.shape),
                params=sum(p.numel() for p in net.parameters()),model_sha256=sha(inspect.getfile(type(net))),
                input="current 2x RGB and measured joints + gripper",label="command t+1..t+16",
                statistics={k:{s:v.tolist() for s,v in group.items()} for k,group in stats.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"runs/fr3_subtasks_20261217")
    p.add_argument("--cache",type=Path,default=ROOT.parent/"tac-loop/work/d1/cache_all")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(0)
    idx=read_index(a.root)
    with torch.inference_mode():
        result=[check_task(a.cache,idx,k) for k in ("draw","dispense")]
    write(a.out,dict(scope="ACT input and output interface only. Random initialization, zero steps, no scores.",
                     index=sha(a.root/"index.json"),tasks=result))
    print([(r["task"],r["train_windows"],r["shape"]) for r in result])


if __name__=="__main__":
    main()
