"""Independent FR3 task fits with common absolute targets and per-window paired draws."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from fr3_subtasks import TASKS, ROOT, layout, read_index, sha, write
from openvitac_fm import build, digest, loss, sample, scores, statistics
from openvitac_readout import build_readout
from train_casr_crossed import bind, sources
sys.path.insert(0,str(ROOT))
from scripts.eval_policy import window_seed

SEEDS = (0,1,2)
DRAWS = 4
MIDPOINT = 10
BATCH = 128
MODES = ("state","vision","touch","parallel","hybrid","query")
LOOPS = ("loop_fixed","loop_refresh")
ALL = MODES + LOOPS
STEPS = 8000


def verify_features(root, index):
    feat = root/"features"
    complete = json.loads((feat/"complete.json").read_text())
    spec = json.loads((feat/"manifest.json").read_text())
    expected = {n for n,r in index["records"].items() if len(layout(r))}
    if (set(complete["files"])!=expected or complete["manifest"]!=sha(feat/"manifest.json")
            or spec["index"]!=sha(root/"index.json") or spec["builder"]!=sha(ROOT/"scripts/fr3_subtasks.py")
            or spec["ae"]!=sha(ROOT/"runs/tactile_ae_v3.pt")
            or any(sha(ROOT/p)!=h for p,h in spec["scripts"].items())):
        raise ValueError("mismatched encoder, source, feature coverage or split")
    for name,h in complete["files"].items():
        if sha(feat/(name+".npz"))!=h:
            raise ValueError(f"invalid frozen bank for {name}")


def load_task(root, index, task, dev):
    # Avoid retaining a full copy of all four stages in host memory.
    key = TASKS.index(task)
    totals = [index["totals"][s][task]["windows"] for s in ("train","val")]
    n = sum(totals)
    ids = np.empty((n,2),dtype="i8")
    cond,anchor,target = [np.empty((n,*shape),dtype="f") for shape in [(32,),(8,),(16,8)]]
    video,touch = [torch.empty(n,t,dim,dtype=torch.float16,device=dev) for t,dim in ((64,1024),(16,512))]
    start = 0
    for subset,stop in zip(("train","val"),(totals[0],n)):
        for name in index["split"][subset]:
            lut = layout(index["records"][name])
            keep = lut[:,0]==key
            if not keep.any():
                continue
            ix = slice(start,start+int(keep.sum()))
            with np.load(root/"features"/(name+".npz"),allow_pickle=False) as rec:
                np.testing.assert_array_equal(rec["ids"],lut)
                ids[ix,0] = int(name[2:])
                ids[ix,1] = lut[keep,1]
                cond[ix],anchor[ix],target[ix] = (rec[k][keep] for k in ("condition","anchor","target"))
                video[ix].copy_(torch.from_numpy(rec["video"][keep]))
                touch[ix].copy_(torch.from_numpy(rec["touch"][keep]))
            start = ix.stop
        if start!=stop:
            raise ValueError("split count mismatch")
    nt = totals[0]
    norm = {k:torch.as_tensor(v,device=dev) for k,v in statistics(cond[:nt],target[:nt]).items()}
    # Nearest training observation using only the standardized 32-D proprioceptive history.
    c = (torch.from_numpy(cond).to(dev)-norm["cm"])/norm["cs"]
    with torch.no_grad():
        match = torch.cat([torch.cdist(cc,c[:nt],compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                           for cc in c[nt:].split(256)])
    y = (torch.from_numpy(target[:nt]).to(dev)-norm["ym"])/norm["ys"]
    val_ids = ids[nt:]
    z = torch.stack([torch.stack([torch.randn(16,8,generator=torch.Generator().manual_seed(
        window_seed(draw,(f"ep{ep:03d}",int(t)),"sample"))) for ep,t in val_ids]) for draw in range(DRAWS)]).to(dev)
    return dict(video=video,touch=touch,c=c,y=y,z=z,nt=nt,match=match,norm=norm,
                ids=ids,cond=cond,anchor=anchor,target=target)


def build_model(mode,dev):
    if mode=="state":
        return build(32).to(dev)
    name = "loop" if mode in LOOPS else "parallel" if mode=="touch" else mode
    model = build_readout(name,32,dev)
    if mode in LOOPS:
        model["net"].read_mode = mode.split("_")[1]
    return model


def cases(mode):
    keys = ["native"]
    if mode not in ("state","touch"):
        keys.append("video")
    if mode in ("hybrid","query",*LOOPS):
        keys.append("query")
    if mode in ("hybrid","parallel","touch"):
        keys.append("direct")
    return keys


def velocity(model, mode, bank, idx, case="native"):
    if mode=="state":
        return model
    j = bank["match"][idx-bank["nt"]] if case!="native" else idx
    if mode=="touch":
        # This control bypasses video projection and embeddings. All keys/values are constant.
        memory = torch.zeros(len(idx),64,512,device=idx.device)
    else:
        memory = model["memory"].project(bank["video"][j if case=="video" else idx].float())
    tac = bank["touch"]
    if mode in LOOPS:
        live = tac[j if case=="query" else idx].float()
        def evaluate(x,tau,global_cond):
            return model["net"](x,tau,live,memory,global_cond)
        return evaluate
    if mode=="hybrid" and case in ("direct","query"):
        return bind(model,"block1",tac[j if case=="direct" else idx].float(),memory,
                    query=tac[j if case=="query" else idx].float())
    use = j if case in ("direct","query") else idx
    return bind(model,"block1",tac[use].float(),memory)


def baseline_predictions(bank):
    nt = bank["nt"]
    q = bank["cond"]
    # A matched 32-D ridge probe. The intercept is unpenalized.
    x = q.astype("d")
    x = (x-x[:nt].mean(0))/x[:nt].std(0).clip(1e-5)
    y = bank["target"][:nt].reshape(nt,-1).astype("d")
    b = np.linalg.solve(x[:nt].T@x[:nt]+np.eye(x.shape[1]),x[:nt].T@(y-y.mean(0)))
    pred = (x[nt:]@b+y.mean(0)).reshape(-1,16,8)
    return dict(hold=bank["anchor"][nt:,None].repeat(16,axis=1),
                hold_state=q[nt:,None,:8].repeat(16,axis=1),ridge=pred)


def data_record(bank):
    nt = bank["nt"]
    arrays = dict(ids=bank["ids"][nt:],target=bank["target"][nt:],anchor=bank["anchor"][nt:],
                  donors=bank["ids"][bank["match"].cpu().numpy()],**baseline_predictions(bank))
    return arrays


def prepare_reference(folder,bank):
    folder.mkdir(exist_ok=True,parents=True)
    arrays = data_record(bank)
    f = folder/"validation.npz"
    if f.exists():
        with np.load(f,allow_pickle=False) as previous:
            for key,x in arrays.items():
                np.testing.assert_allclose(x,previous[key],atol=1e-7,rtol=0)
    else:
        with f.open("xb") as stream:
            np.savez_compressed(stream,**arrays)
    return sha(f)


def protocol(root, index, task, mode, seed, steps, rev, reference):
    site = mode if mode in LOOPS else "none" if mode=="state" else "block1"
    config = dict(task=task,mode=mode,site=site,seed=seed,batch=BATCH,steps=steps,lr=2e-4,
                  horizon=16,draws=DRAWS,midpoint=MIDPOINT,objective="fm",target="absolute command +1 to +16")
    keys = ("train_fr3_subtasks","fr3_subtasks","eval_policy","action_diagnostics")
    src = {**sources(),**{f"scripts/{f}.py":sha(ROOT/"scripts"/(f+".py")) for f in keys}}
    return dict(config=config,config_sha256=digest(config),git=rev,source_sha256=src,seed=seed,
                split_sha256=digest(index["split"]),index_sha256=sha(root/"index.json"),
                feature_sha256=sha(root/"features/complete.json"),validation_sha256=reference,
                sampling="iid train windows with replacement; independent index, noise, tau streams seed+1000,2000,3000",
                inference="window_seed(draw,(episode,t),sample); matched training donors by 32-D state history",
                train=index["totals"]["train"][task],val=index["totals"]["val"][task])


@torch.inference_mode()
def predict(model,mode,bank,out):
    model.eval()
    pred,metrics = {},{}
    nt = bank["nt"]
    norm,c,z = bank["norm"],bank["c"],bank["z"]
    ids = torch.arange(nt,len(c),device=c.device)
    for case in cases(mode):
        a = []
        for idx in ids.split(256):
            v = velocity(model,mode,bank,idx,case)
            draws = torch.stack([sample(v,c[idx],noise[idx-nt],MIDPOINT) for noise in z])
            a.append((draws*norm["ys"]+norm["ym"]).cpu().numpy())
        pred[case] = np.concatenate(a,axis=1)
        metrics[case] = scores(pred[case],bank["target"][nt:])
    with (out/"val.npz").open("xb") as f:
        np.savez_compressed(f,ids=bank["ids"][nt:],**pred)
    write(out/"metrics_dim.json",{k:v["per_dim"] for k,v in metrics.items()})
    write(out/"eval_val.json",metrics)
    return metrics["native"]


def run(out,plan,bank,dev):
    cfg = plan["config"]
    seed,mode,steps = cfg["seed"],cfg["mode"],cfg["steps"]
    files = ("manifest.json","policy.pt","val.npz","metrics_dim.json","eval_val.json","progress.jsonl")
    if out.exists():
        old = json.loads((out/"manifest.json").read_text())
        if any(old[k]!=v for k,v in plan.items()):
            raise ValueError(f"conflict at {out}")
        checks = json.loads((out/"completed.json").read_text())["sha256"]
        if any(checks[f]!=sha(out/f) for f in files):
            raise ValueError(f"changed outputs at {out}")
        print("VERIFIED",out,flush=True)
        return
    start = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(mode,dev)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.01,fused=True)
    out.mkdir(exist_ok=False,parents=True)
    params = sum(p.numel() for p in model.parameters())
    write(out/"manifest.json",dict(**plan,params=params,device=torch.cuda.get_device_name(dev),torch=str(torch.__version__)))
    rng,rz,rt = (torch.Generator(device=dev).manual_seed(seed+k) for k in (1000,2000,3000))
    model.train()
    rolling = torch.zeros((),device=dev)
    warm,last = min(250,max(1,steps//10)),0
    print("TRAIN",out,steps,params,flush=True)
    with (out/"progress.jsonl").open("x") as log:
        for step in range(1,steps+1):
            frac = max(0,(step-warm)/(steps-warm))
            lr = cfg["lr"]*min(1,step/warm)*(.05+.95*(1+math.cos(math.pi*frac))/2)
            opt.param_groups[0]["lr"] = lr
            idx = torch.randint(bank["nt"],(BATCH,),generator=rng,device=dev)
            noise = torch.randn(BATCH,16,8,generator=rz,device=dev)
            tau = torch.rand(BATCH,device=dev,generator=rt)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                v = velocity(model,mode,bank,idx)
                value = loss(v,bank["c"][idx],bank["y"][idx],noise,tau)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            rolling += value.detach()
            if step in (1,steps) or step%1000==0:
                rec = dict(step=step,loss=rolling.item()/(step-last),seconds=time.monotonic()-start,lr=lr)
                print(json.dumps(rec,allow_nan=False),file=log,flush=True)
                print(out.name,step,round(rec["loss"],6),round(rec["seconds"],2),flush=True)
                last = step
                rolling.zero_()
    ck = dict(state_dict=model.state_dict(),norm={k:v.cpu() for k,v in bank["norm"].items()},
              config=cfg,code=plan["source_sha256"],index=plan["index_sha256"],features=plan["feature_sha256"])
    with (out/"policy.pt").open("xb") as f:
        torch.save(ck,f)
    result = predict(model,mode,bank,out)
    write(out/"completed.json",dict(sha256={f:sha(out/f) for f in files},seconds=time.monotonic()-start))
    print("RESULT",out,"mrad",round(result["joint"]["chunk"]*1000,3),"gripper",
          round(result["gripper"]["chunk"],5),"seconds",round(time.monotonic()-start,1),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    p.add_argument("--modes",nargs="+",choices=ALL,default=MODES)
    p.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=SEEDS)
    p.add_argument("--steps",type=int,default=STEPS)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--rev",default=None,help="git source revision for an archived remote copy")
    a = p.parse_args()
    if a.steps<2 or not a.name.replace("_","").isalnum():
        p.error("invalid name or budget")
    rev = a.rev or subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    torch.set_num_threads(3)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    torch.set_float32_matmul_precision("high")
    index = read_index(a.root)
    verify_features(a.root,index)
    for task in a.tasks:
        bank = load_task(a.root,index,task,dev)
        folder = a.root/"models"/a.name/task
        ref = prepare_reference(folder,bank)
        for seed in a.seeds:
            for mode in a.modes:
                plan = protocol(a.root,index,task,mode,seed,a.steps,rev,ref)
                run(folder/f"{mode}_s{seed}",plan,bank,dev)
                gc.collect()
                torch.cuda.empty_cache()
        del bank
        torch.cuda.empty_cache()
    print("COMPLETE",a.name,a.tasks,a.modes,flush=True)


if __name__=="__main__":
    main()
