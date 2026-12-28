"""Immutable, device-resident development inputs with train-only statistics."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from adaptive_plan import TRAIN, TM, UNI, read, sha, require
from adaptive_policy import fields, keyed_noise, tensor_hashes
import openvitac_fm as fm

SHAPES={"current":(64,1024),"past":(64,1024),"touch":(16,512),"instant":(2,64),"length":()}


class Bank:
    def __init__(self,root,task,device,mode=None):
        folder=Path(root)/task
        table=read(folder/"complete.json")
        self.cache_sha=sha(folder/"complete.json")
        self.task=task
        self.nt=nt=table["ntrain"]
        self.n=n=nt+table["nval"]
        self.device=device
        self.manifest=table
        require(table["task"]==task and (nt,table["nval"])==(TRAIN[task][0],TRAIN[task][1] or table["nval"])
                and nt<n and sha(folder/"sensor.pt")==table["sensor_sha256"], "invalid task bank")
        selected=fields(mode) if mode is not None else tuple(SHAPES)
        self.features={k:torch.empty((n,*SHAPES[k]),device=device,
                            dtype=torch.int64 if k=="length" else torch.float16) for k in selected}
        self.ids=np.empty((n,2),np.int64)
        self.q=np.empty((n,9 if task==TM else 8),np.float32)
        self.y=np.empty((n,16,8),np.float32)
        i=0
        for shard in table["shards"]:
            file=folder/shard["file"]
            j=i+shard["n"]
            require(i<j<=n and (j<=nt or i>=nt) and shard["split"]==("train" if j<=nt else "val")
                    and folder.resolve() in file.resolve().parents and sha(file)==shard["sha256"],"invalid shard "+str(file))
            with np.load(file,allow_pickle=False) as a:
                for k,m in (("ids",self.ids),("state",self.q),("target",self.y)):
                    v=a[k]
                    require(v.dtype==m.dtype and v.shape==m[i:j].shape and np.isfinite(v).all(),k)
                    m[i:j]=v
                for k,m in self.features.items():
                    v=torch.from_numpy(a[k])
                    require(v.shape==m[i:j].shape and v.dtype==m.dtype,k)
                    m[i:j].copy_(v,non_blocking=True)
            i=j
        require(i==n and len(np.unique(self.ids,axis=0))==n and
                not set(self.ids[:nt,0]).intersection(self.ids[nt:,0]),"split or window mismatch")
        length=self.features["length"]
        require(bool(((length>=0)&(length<=31)).all()),"invalid history")
        for k,arr in self.features.items():
            require(all(bool(torch.isfinite(z).all()) for z in arr.split(2048)),k)
        if task in (TM,UNI):
            np.testing.assert_array_equal(length.cpu().numpy(),np.minimum(self.ids[:,1],31))
        stats=fm.statistics(self.q[:nt],self.y[:nt])
        self.norm={k:torch.as_tensor(x,device=device) for k,x in stats.items()}
        if task==TM:
            from recog07_freeze_train import REFERENCE_STATS
            require(tensor_hashes(self.norm)==REFERENCE_STATS,"different native S3 train normalization")
        self.state=torch.from_numpy(self.q).to(device)
        self.c=(self.state-self.norm["cm"])/self.norm["cs"]
        self.x1=(torch.from_numpy(self.y).to(device)-self.norm["ym"])/self.norm["ys"]

    def batch(self,mode,index):
        return {k:self.features[k][index] for k in fields(mode)}

    def probe_indices(self):
        eps,first=np.unique(self.ids[:self.nt,0],return_index=True)
        episodes=eps[np.argsort(first)]
        require(len(episodes)>=4,"probe needs four trajectories")
        rows=[]
        for ep in episodes[np.linspace(0,len(episodes)-1,4,dtype=int)]:
            ix=np.where(self.ids[:self.nt,0]==ep)[0]
            ix=ix[self.features["length"][ix].cpu().numpy()>0]
            require(len(ix)>=2,"no valid history in probe")
            rows.extend(ix[[len(ix)//4,(3*len(ix))//4]])
        return np.array(rows,dtype=np.int64)

    def draw(self,idx,draw):
        return torch.stack([keyed_noise(self.task,int(e),int(t),draw) for e,t in self.ids[idx]]).to(self.device)

