"""Localize archived H200 vs online L20 output differences on a validation demonstration.

Recompute one-window offline encodings from raw data using the dataset loader.
Never replace the original archived comparisons or use these results to select a checkpoint.
"""
from pathlib import Path
import argparse
import numpy as np
import torch

from action_diagnostics import save_json
from openvitac_fm import sample
from tacmind_features import (CAMERAS,TACTILE,history,frames,camera_image,tactile_image,
                             tactile_tokens,visual_tokens,windows)
from tacmind_rollout import checksum,read,require,selected,MODES
from tacmind_worker import Worker,val_inputs,checkpoint
from train_tacmind import MIDPOINT,noise,readout
from tacloop.datasets.tacmind import TacMindDataset,_h264_rows


def raw_sensors(root,task,seed):
    folder = root/"hdf5"/task
    name = task+"/"+str(seed)
    row = selected(folder,task)[-1]
    require(row["seed"]==seed,"different validation sample")
    ds = TacMindDataset(folder/row["file"],cam_size=None,split="val",
                        splits=dict(train=[],val=[name],test=[]))
    with ds.open_episode(name) as ep:
        span = slice(0,79)
        def decode(keys,process):
            return np.stack([np.stack([process(x) for x in _h264_rows(ep.demo["obs"][key],slice(0,64))])
                             for key in keys],axis=1)
        c,y = windows(ep.proprio(span),ep.action(span))
        return decode(CAMERAS,camera_image),decode(TACTILE,tactile_image),ep.proprio(span),c,y


def diff(x,y):
    d = np.abs(x-y)
    arm,grip = float(d[...,:7].max()*1000),float(d[...,7].max())
    return dict(max_arm_mrad=arm,max_grip=grip,passed=arm<=5 and grip<=.05)


@torch.inference_mode()
def check(root,out):
    task = "recog/07"
    seed,packets,target = val_inputs(root,task)
    video,pads,state,c,y = raw_sensors(root,task,seed)
    folder = root/"cache_v1"/task
    path = folder/f"{seed}.npz"
    require(checksum(path)==read(folder/"complete.json")["files"][path.name],"wrong feature file")
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["cond"][:64],c)
        np.testing.assert_array_equal(cache["y"][:64],y)
        x0,z0 = cache["full"],cache["touch"]
    for t,p in packets.items():
        np.testing.assert_array_equal(p["state"],state[history(t,9)])
        np.testing.assert_array_equal(p["rgb"],video[frames(t)])
        np.testing.assert_array_equal(p["touch"],pads[history(t)])
        np.testing.assert_array_equal(y[t],target[t:t+16])
    worker = Worker(root)
    worker.load(task,MODES[0])
    dev = worker.device
    pix = torch.as_tensor(video,device=dev).permute(0,1,4,2,3)
    pad = torch.as_tensor(pads,device=dev)
    clips = {t:(visual_tokens(worker.vm,pix,frames([t])),tactile_tokens(worker.ae,pad,history([t])))
             for t in packets}
    rows = []
    for mode in MODES:
        worker.load(task,mode)
        folder = checkpoint(root,task,mode)
        with np.load(folder/"val.npz") as data:
            ids = data["ids"]
            ref = data["native"][0]
        n = worker.norm
        def offline(ix,x,z):
            cond = (torch.as_tensor(c[ix],device=dev)-n["cm"])/n["cs"]
            flow = readout(worker.net,z.float(),x)
            eps = torch.stack([noise(0,task,seed,int(t)) for t in ix]).to(dev)
            return (sample(flow,cond,eps,MIDPOINT)*n["ys"]+n["ym"]).cpu().numpy()
        for t,p in packets.items():
            require(ids[t].tolist()==[seed,t],"unmatched validation window")
            fresh = worker.predict(seed,t,**p)
            x,z = clips[t]
            replay = offline([t],x,z)[0]
            ox,oz = [torch.as_tensor(a[t:t+1],device=dev) for a in (x0,z0)]
            cached = offline([t],ox,oz)[0]
            entry = dict(mode=mode,seed=seed,t=t,checkpoint=checksum(folder/"policy.pt"),
                         online_vs_original=diff(fresh,ref[t]),online_vs_same_device_offline=diff(fresh,replay),
                         cached_single_vs_original=diff(cached,ref[t]),online_vs_cached_single=diff(fresh,cached),
                         visual_token_rms=float((x.float()-ox.float()).square().mean().sqrt()),
                         tactile_token_rms=float((z.float()-oz.float()).square().mean().sqrt()))
            rows.append(entry)
            print(mode,t,[round(entry[k]["max_arm_mrad"],5) for k in
                  ("online_vs_original","online_vs_same_device_offline","cached_single_vs_original",
                   "online_vs_cached_single")],flush=True)
    out.mkdir(parents=True,exist_ok=False)
    result = dict(task=task,device=torch.cuda.get_device_name(),cache_sha256=checksum(path),rows=rows,
                  archived_passed=all(r["online_vs_original"]["passed"] for r in rows),
                  same_device_passed=all(r["online_vs_same_device_offline"]["passed"] for r in rows),
                  pixels_tactile_state_commands_identical=True)
    save_json(out/"metrics.json",result)
    require(result["same_device_passed"],"raw sensor path mismatch")
    save_json(out/"complete.json",dict(sha256=checksum(out/"metrics.json"),checks=len(rows)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    check(args.root,args.out)
