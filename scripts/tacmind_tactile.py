"""M04. Matched continuous tactile AEs, followed by the same full-history FM trainer."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from action_diagnostics import save_json
from openvitac_fm import ROOT, digest, sha
from sim_touch_codes import (STEPS, expand_tokens, latent, make_model, render, source_lock,
                             token_positions)
from tacmind_features import (H, TASKS, TACTILE, TacMindDataset, check_catalog, history,
                              read_sensors, require, stream)
from train_tacmind import load_bank,train_one

REFERENCES = ("template","window")
BATCH = 24
MODES = ("query","parallel","hybrid")


def center(x,ref,rest,scale):
    """Input B x T x 2 x H x W. A temporal mean is causal within the observed history."""
    require(ref in REFERENCES,"unknown tactile reference")
    center = rest if ref=="template" else x.mean(1,keepdim=True)
    return ((x-center)/scale).transpose(1,2).reshape(-1,32,1,28,16)


def objective(y,x,delta):
    return F.mse_loss(y,x)+delta*F.mse_loss(y.diff(dim=1),x.diff(dim=1))


def raw_data(root,task,bank,dev):
    table = check_catalog(root,task)
    names = table["split"]["train"]+table["split"]["val"]
    ds = TacMindDataset(root/"hdf5"/task/"episodes",cam_size=None)
    offsets = []
    offset = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        pads = list(stream(pool,partial(read_sensors,ds,TACTILE),names))
    for name,data in zip(names,pads):
        offsets.append(offset+history(np.arange(len(data)-H+1)))
        offset += len(data)
    ntrain = len(table["split"]["train"])
    require(sum(map(len,offsets[:ntrain]))==bank["nt"] and
            sum(map(len,offsets))==len(bank["c"]),"incompatible tactile windows")
    raw = np.concatenate(pads)
    train = raw[:sum(map(len,pads[:ntrain]))].astype("f")/255
    with np.load(root/"cache_v1"/task/"sensor.npz") as f:
        rest,scale = f["rest"],float(f["scale"])
    np.testing.assert_array_equal(rest,train.mean(0,dtype="d").astype("f"))
    np.testing.assert_allclose(scale,max(float((train-rest).std()),1e-5),rtol=1e-6)
    return dict(pads=torch.as_tensor(raw,device=dev).float()/255,
                indices=torch.as_tensor(np.concatenate(offsets),device=dev),
                rest=torch.as_tensor(rest,device=dev),scale=scale,
                pixels=hashlib.sha256(raw).hexdigest(),nt=bank["nt"])


def inputs(data,ref,ix):
    return center(data["pads"][data["indices"][ix]],ref,data["rest"],data["scale"])


@torch.no_grad()
def encode(net,data,ref,dev):
    net.eval().requires_grad_(False)
    zs,errors = [],[]
    pos = token_positions(dev)
    for j in range(0,len(data["indices"]),96):
        x = inputs(data,ref,slice(j,j+96))
        z = latent(net,x)
        y = render(net,z)
        zs.append(expand_tokens(z.reshape(-1,16,64).half(),pos).half())
        errors.append(torch.stack([r.reshape(len(r)//2,-1).square().mean(1)
                                    for r in (y-x,(y-x).diff(dim=1))],dim=1))
    z = torch.cat(zs)
    val = torch.cat(errors)[data["nt"]:]
    require(bool(torch.isfinite(z).all()) and len(val)>0,"invalid tactile representation")
    return z,dict(pixel_mse=float(val[:,0].mean()),difference_mse=float(val[:,1].mean()))


def fit(a,dest,data,dev,delta,seed):
    torch.manual_seed(seed)
    net = make_model(dev)
    order = np.random.default_rng(seed+1000).integers(data["nt"],size=(STEPS,BATCH))
    plan = dict(task=a.task,seed=seed,reference=a.ref,delta=delta,steps=STEPS,batch=BATCH,
                git=os.environ["CASR_GIT_REVISION"],order=hashlib.sha256(order.astype("<i8")).hexdigest(),
                cache=sha(a.root/"cache_v1"/a.task/"complete.json"),calibration="common train-only scale",
                split_sha256=check_catalog(a.root,a.task)["split_sha256"],pixels=data["pixels"],
                optimizer="AdamW lr 0.0003 decay 0.01 clip 1",codepath="continuous only",
                params=sum(p.numel() for p in net.parameters()),sources={**source_lock(),
                    "scripts/tacmind_features.py":sha(ROOT/"scripts/tacmind_features.py"),
                    "scripts/train_tacmind.py":sha(ROOT/"scripts/train_tacmind.py"),
                    "scripts/tacmind_tactile.py":sha(__file__)})
    plan["config_sha256"] = digest(plan)
    out = dest/a.task/f"encoder_s{seed}"
    if (out/"completed.json").is_file():
        old = json.loads((out/"manifest.json").read_text())
        complete = json.loads((out/"completed.json").read_text())
        require(old==plan and sha(out/"encoder.pt")==complete["weights"],"changed M04 encoder")
        net.load_state_dict(torch.load(out/"encoder.pt",map_location="cpu",weights_only=True)["weights"])
    else:
        out.mkdir(exist_ok=False,parents=True)
        save_json(out/"manifest.json",plan)
        opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
        start = time.monotonic()
        net.train()
        for j,ix in enumerate(torch.as_tensor(order,device=dev).unbind()):
            x = inputs(data,a.ref,ix)
            loss = objective(render(net,latent(net,x)),x,delta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if (j+1)%500==0:
                print("AE",a.task,a.ref,delta,seed,j+1,float(loss.detach()),time.monotonic()-start,flush=True)
        with (out/"encoder.pt").open("xb") as f:
            torch.save(dict(weights=net.state_dict(),rest=data["rest"].cpu(),scale=data["scale"],
                            plan=plan),f)
    z,err = encode(net,data,a.ref,dev)
    summary = dict(weights=sha(out/"encoder.pt"),manifest=sha(out/"manifest.json"),
                   tokens=hashlib.sha256(z.cpu().numpy()).hexdigest(),**err)
    if not (out/"completed.json").exists():
        save_json(out/"completed.json",summary)
    else:
        require(summary==complete,"encoder replay mismatch")
    return z,dict(fitted_on=a.task,seed=seed,reference=a.ref,delta=delta,**summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--ref",choices=REFERENCES,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    dev = torch.device("cuda:0")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    cache = a.root/"cache_v1"
    bank = load_bank(cache,a.root,a.task,dev)
    data = raw_data(a.root,a.task,bank,dev)
    bank["train_video"] = bank["full"]
    for seed in (0,1,2):
        for delta in (0,1):
            dest = a.out/f"{a.ref}_d{delta}"
            torch.set_float32_matmul_precision("highest")
            bank["touch"],tag = fit(a,dest,data,dev,delta,seed)
            torch.set_float32_matmul_precision("high")
            for mode in MODES:
                run = argparse.Namespace(root=a.root,cache=cache,task=a.task,mode=mode,
                                         seed=seed,steps=8000,out=dest)
                path = dest/a.task/f"{mode}_s{seed}"
                if (path/"completed.json").exists():
                    record = json.loads((path/"completed.json").read_text())
                    cfg = json.loads((path/"manifest.json").read_text())["config"]
                    require(cfg["tactile_ae"]==tag and all(sha(path/k)==h for k,h in
                            record["sha256"].items()),"changed M04 policy")
                    continue
                train_one(run,bank,dev,"full",tactile_ae=tag)
    print("COMPLETE",a.task,a.ref,flush=True)


if __name__=="__main__":
    main()
