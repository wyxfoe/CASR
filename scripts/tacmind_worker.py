"""Seed-zero TacMind worker. Uses the exact frozen encoders and FM sampler from training."""
from __future__ import annotations

import argparse
from pathlib import Path
import socket
import time

import numpy as np
import torch

from action_diagnostics import save_json
from openvitac_fm import ROOT, condition, digest, sample
from openvitac_readout import build_readout
from tacmind_features import (calibrate, check_catalog, encoders, jepa_sha, tactile_tokens,
                              visual_tokens)
from tacmind_rollout import (MODES, TASKS, checksum, preprocess, read, receive, require, internal_run, valid_request,
                             selected, send, CAMERAS, PADS)
from train_tacmind import MIDPOINT, noise, readout, versions


def checkpoint(root,task,mode):
    return root/"policy"/internal_run(task)/task/(mode+"_s0")


def validate_plan(root,task,mode,hashes,video,tokenizer):
    path = checkpoint(root,task,mode)
    info = read(path/"completed.json")
    for file in ("policy.pt","val.npz","manifest.json"):
        require(checksum(path/file)==info["sha256"][file],"corrupt artifact "+file)
    plan = read(path/"manifest.json")
    cfg = plan["config"]
    require(digest(cfg)==plan["config_sha256"] and cfg["task"]==task and cfg["mode"]==mode
            and cfg["seed"]==plan["seed"]==0 and cfg["history"]==32 and cfg["execution"]==4
            and cfg["midpoint"]==MIDPOINT==10 and cfg["site"]=="block1" and cfg["steps"]==8000
            and cfg["horizon"]==16 and cfg["action_offset"]==0 and cfg.get("train_view","full")=="full",
            "development policy mismatch")
    origin = dict(hashes)
    if plan["git"] in ("a9aad8eadb69a3a147654847773ef18c7cdd3f01",
                       "1bb3ada49fe38804187880f46af6df67bd9fa9da"):
        # Pre-M01 trainer. Its full-history, block-one path is checked against archived outputs.
        origin["scripts/train_tacmind.py"]="1a2e316117801e68c7f9907039ba5298e951360a809406b669755c10d6118a07"
    require(plan["source_sha256"]==origin,"policy source mismatch")
    base = root/"cache_v1"/task
    spec = read(base/"complete.json")
    cat = check_catalog(root,task)
    require(plan["cache_sha256"]==checksum(base/"complete.json")
            and spec["catalog"]==checksum(root/"hdf5"/task/"verified.json")
            and plan["split_sha256"]==cat["split_sha256"]==spec["split_sha256"]
            and spec["names"]==cat["split"]["train"]+cat["split"]["val"] and spec["ntrain"]==80
            and spec["source"]==checksum(ROOT/"scripts/tacmind_features.py")
            and all(checksum(ROOT/file)==h for file,h in spec["encoding"].items())
            and spec["files"]["sensor.npz"]==checksum(base/"sensor.npz")
            and spec["ae"]==tokenizer and spec["jepa"]==video,"incompatible sensors")
    return plan


class Worker:
    def __init__(self,root):
        self.root = root
        self.device = torch.device("cuda:0")
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        tok = ROOT/"runs/tactile_ae_v3.pt"
        self.hashes,self.video,self.tok = versions(),jepa_sha(),checksum(tok)
        self.vm,self.ae = encoders(tok,self.device)
        self.key = None

    def load(self,task,mode):
        if self.key==(task,mode):
            return
        require(task in TASKS and mode in MODES,"unregistered policy")
        plan = validate_plan(self.root,task,mode,self.hashes,self.video,self.tok)
        weights = torch.load(checkpoint(self.root,task,mode)/"policy.pt",map_location="cpu",
                             weights_only=True)
        require(weights["plan"]==plan,"unmatched weights")
        model = build_readout(mode,36,self.device)
        model.load_state_dict(weights["state_dict"],strict=True)
        self.net = model.eval()
        self.norm = {k:v.to(self.device) for k,v in weights["normalization"].items()}
        with np.load(self.root/"cache_v1"/task/"sensor.npz") as f:
            calibrate(self.ae,f["rest"],f["scale"])
        self.key = task,mode

    @torch.inference_mode()
    def predict(self,seed,t,state,rgb,touch):
        task,mode = self.key
        require(state.shape==(9,9) and rgb.shape==(4,2,256,256,3) and touch.shape==(32,2,28,16)
                and rgb.dtype==touch.dtype==np.uint8 and state.dtype==np.float32
                and np.isfinite(state).all(),"invalid observation")
        n = self.norm
        c = (torch.as_tensor(condition(state[None]),device=self.device)-n["cm"])/n["cs"]
        eps = noise(0,task,seed,t).unsqueeze(0).to(self.device)
        pixels = torch.as_tensor(rgb,device=self.device).permute(0,1,4,2,3)
        v = visual_tokens(self.vm,pixels,np.arange(4)[None])
        tactile = torch.as_tensor(touch,device=self.device)
        z = tactile_tokens(self.ae,tactile,np.arange(32)[None]).float()
        flow = readout(self.net,z,v)
        action = sample(flow,c,eps,MIDPOINT)*n["ys"]+n["ym"]
        return action[0].cpu().numpy()


def serve(s,worker):
    send(s,ready=1)
    while True:
        msg = receive(s)
        if not msg:
            return
        task,mode,seed,t = map(int,msg.pop("key"))
        require(0<=task<len(TASKS) and 0<=mode<len(MODES) and valid_request(worker.root,TASKS[task],seed,t),
                "outside development schedule")
        worker.load(TASKS[task],MODES[mode])
        send(s,target=worker.predict(seed,t,**msg))


def val_inputs(root,task):
    from collections import deque
    from openvitac_transfer import pack_history
    from tacloop.datasets.tacmind import TacMindDataset,_h264_rows

    folder = root/"hdf5"/task
    row = selected(folder,task)[-1]
    path = folder/row["file"]
    require(checksum(path)==row["sha256"],"modified validation recording")
    name = f'{task}/{row["seed"]}'
    ds = TacMindDataset(path,cam_size=None,split="val",splits=dict(train=[],val=[name],test=[]))
    history = deque(maxlen=32)
    packets = {}
    with ds.open_episode(f'{task}/{row["seed"]}') as ep:
        rows = slice(0,64)
        streams = {k:_h264_rows(ep.demo["obs"][k],rows) for k in CAMERAS+PADS}
        state = ep.proprio(rows)
        target = ep.action(slice(0,79))
        for t in range(64):
            obs = {"observation.state":torch.from_numpy(state[t])}
            for k,it in streams.items():
                obs["observation.images."+k] = torch.from_numpy(it[t])
            history.extend([preprocess(obs)]*(32 if t==0 else 1))
            if t in (0,31,63):
                packets[t] = pack_history(history)
    return row["seed"],packets,target


def check(worker,out,efficiency):
    out.mkdir(exist_ok=False,parents=True)
    metrics = []
    for task in TASKS:
        seed,packets,target = val_inputs(worker.root,task)
        for mode in MODES:
            worker.load(task,mode)
            path = checkpoint(worker.root,task,mode)
            with np.load(path/"val.npz") as data:
                ids = data["ids"]
                y = data["target"]
                pred = data["native"][0]
            diffs = []
            for t,packet in packets.items():
                (index,) = np.flatnonzero((ids==[seed,t]).all(axis=1))
                np.testing.assert_array_equal(y[index],target[t:t+16])
                diffs.append(worker.predict(seed,t,**packet)-pred[index])
            err = np.stack(diffs)
            row = dict(task=task,mode=mode,sample=seed,ticks=list(packets),
                       max_arm_mrad=float(np.abs(err[:,:,:7]).max()*1000),
                       arm_rms_mrad=float(np.sqrt(np.mean(err[:,:,:7]**2))*1000),
                       max_gripper=float(np.abs(err[:,:,7]).max()),
                       params=sum(p.numel() for p in worker.net.parameters()),
                       checkpoint=checksum(path/"policy.pt"))
            if efficiency:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                latency = []
                for i in range(35):
                    t = list(packets)[i%3]
                    start = time.perf_counter()
                    worker.predict(seed,t,**packets[t])
                    torch.cuda.synchronize()
                    if i>=5:
                        latency.append((time.perf_counter()-start)*1000)
                row.update(p50_ms=float(np.median(latency)),p95_ms=float(np.percentile(latency,95)),
                           peak_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                           measured_hz=1000/float(np.mean(latency)),milliseconds=latency)
            metrics.append(row)
            print(row["task"],mode,"arm mrad",row["max_arm_mrad"],"grip",row["max_gripper"],
                  "p95",row.get("p95_ms"),flush=True)
    report = dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),rows=metrics,
                  method="one RGB/touch history, frozen encoders and FM, batch 1, no IPC or physics",
                  passed=all(r["max_arm_mrad"]<=5 and r["max_gripper"]<=.05 for r in metrics))
    save_json(out/"metrics.json",report)
    require(report["passed"],"online/offline disagreement, inspect metrics.json")
    save_json(out/"complete.json",dict(sha256=checksum(out/"metrics.json"),checks=len(metrics)*3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fd",type=int)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--efficiency",action="store_true")
    args = p.parse_args()
    w = Worker(args.root)
    if args.fd is None:
        check(w,args.out,args.efficiency)
    else:
        with socket.socket(fileno=args.fd) as s:
            serve(s,w)


if __name__=="__main__":
    main()
