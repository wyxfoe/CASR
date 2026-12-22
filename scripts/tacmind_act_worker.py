"""Separate ACT Tactile process for the same development schedules as the FM policies."""
from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

import numpy as np
import torch
from safetensors.torch import load_model

from tacmind_rollout import (CAMERAS,PADS,PREFIX,TASKS,checksum,read,receive,require,valid_request,
                             selected,send)

RELEASE = "c32136505ccd13ff919e7bb9623d27617e1466b2"


class Policy:
    def __init__(self,root):
        self.root = root
        require((root/"TacMind/UPSTREAM").read_text().strip()==RELEASE,"wrong ACT adapter")
        sys.path.insert(0,str(root/"TacMind"))
        from policy.adapters import act_tactile
        self.api = act_tactile
        self.task = None
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")

    def load(self,task):
        if self.task==task:
            return
        folder = self.root/"policy/act01"/task/"act_tactile_s0"
        done = read(folder/"completed.json")
        for key in ("model.safetensors","manifest.json","normalization.npz","val.npz"):
            require(checksum(folder/key)==done["sha256"][key],"changed ACT file")
        spec = read(folder/"manifest.json")
        cfg = spec["config"]
        require(spec["task"]==task and cfg["policy_type"]=="act_tactile" and cfg["seed"]==0
                and cfg["chunk_size"]==16 and cfg["steps"]==8000 and spec["adapter"]==RELEASE
                and cfg["action_offset"]==0 and cfg["n_action_steps"]==PREFIX,"incorrect policy")
        self.model = self.api.initialize_model(cfg,restoring=True)
        load_model(self.model,str(folder/"model.safetensors"),strict=True)
        self.model.eval()
        with np.load(folder/"normalization.npz") as z:
            self.stats = dict(z)
        self.check(task,folder)
        self.task = task

    def check(self,task,folder):
        from tacloop.datasets.tacmind import TacMindDataset,_h264_rows
        source = self.root/"hdf5"/task
        row = selected(source,task)[-1]
        name = f'{task}/{row["seed"]}'
        file = source/row["file"]
        require(checksum(file)==row["sha256"],"validation source changed")
        ds = TacMindDataset(file,cam_size=None,split="val",splits=dict(train=[],val=[name],test=[]))
        with ds.open_episode(name) as ep, np.load(folder/"val.npz") as z:
            frames = slice(0,64)
            data = {k:_h264_rows(ep.demo["obs"][k],frames) for k in CAMERAS+PADS}
            for t in (0,31,63):
                ix, = np.flatnonzero((z["ids"]==[row["seed"],t]).all(axis=-1))
                np.testing.assert_array_equal(z["target"][ix],ep.action(slice(t,t+16)))
                pred = self.predict(ep.proprio(frames)[t],**{k:v[t] for k,v in data.items()})
                err = np.max(np.abs(pred-z["native"][ix]),axis=0)
                print("ACT_REPLAY",task,t,float(err[:7].max()),float(err[7]),flush=True)
                require(err[:7].max()<.003 and err[7]<.01,"offline and live ACT predictions disagree")

    @torch.inference_mode()
    def predict(self,state,**images):
        require(state.shape==(9,) and np.isfinite(state).all(),"invalid raw state")
        require(all(images[k].dtype==np.uint8 and images[k].ndim==3 and images[k].shape[-1]==3
                    for k in CAMERAS+PADS),"invalid raw image")
        def stack(keys):
            return torch.from_numpy(np.stack([images[k] for k in keys])[None])
        norm = self.stats
        x = torch.from_numpy(((state-norm["state_mean"])/norm["state_std"])[None])
        data = (x,stack(CAMERAS),stack(PADS),torch.zeros(1,16,8),torch.zeros(1,16,dtype=torch.bool))
        s,v,z,_,_ = self.api.prepare_batch(data,"cuda:0")
        pred,_,_ = self.model(s,v,z)
        return pred[0].cpu().numpy()*norm["action_std"]+norm["action_mean"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--fd",type=int,required=True)
    opts = p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    worker = Policy(opts.root)
    with socket.socket(fileno=opts.fd) as s:
        send(s,ready=1)
        while True:
            msg = receive(s)
            if not msg:
                break
            task,seed,t = map(int,msg.pop("key"))
            require(0<=task<len(TASKS) and valid_request(opts.root,TASKS[task],seed,t),
                    "outside authorized development protocol")
            worker.load(TASKS[task])
            send(s,target=worker.predict(**msg))


if __name__=="__main__":
    main()
