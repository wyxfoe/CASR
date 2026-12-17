"""Paired CASR experiments on crossed geometry, plate location and mass.

Example with the project's training Python:
python scripts/train_casr_crossed.py --root runs/.../crossed/weight_v1 --name primary
Use --pilot for a train-only check. A completed arm is immutable.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from casr_crossed_data import PER_GROUP, STEPS, paired_indices, prepare, read_features
from eval_openvitac_retrieval import path_readout
from openvitac_fm import ROOT, HORIZON, digest, loss, sample, scores, sha, source_hashes, statistics
from openvitac_readout import build_readout, hashes_for_readout

SITES = ("input", "block1")
MODES = ("parallel", "hybrid")
CONTROLS = ("vision", "query")
SEEDS = (0, 1, 2)
DRAWS = 4
BATCH = 128
MIDPOINT = 10
CASES = ("native", "query", "residual", "touch", "video", "proprio")
LOOP_SITES = ("loop_fixed", "loop_refresh")
# Within a quartet independently vary zero time, shared noise and interaction MSE.
# Also cross time with iid draws to separate the effect of just grouping scenes.
COMPONENTS = ("iid_zero", "group100", "group110", "group000", "group001",
              "group010", "group011", "group101")
ORIGINAL_TRAINER = "7b441b0efcdaca0f4f5b9335399b1efa1dd8e01abb04b2a36fcad6b8aa17a93c"


def bind(parts, site, z, mem, *, query=None):
    """Modify one residual position, preserving the original four-block forward."""
    net, casr = parts["net"], parts["casr"]
    if site not in SITES:
        raise ValueError("invalid read position")
    anchor = net.input_proj if site == "input" else net.transformer_blocks[0]

    def add_evidence(module, inputs, h):
        evidence = (casr(h,z,mem) if query is None else
                    path_readout(casr,h,z,mem,z_query=query))
        return h + evidence

    def velocity(x, tau, global_cond):
        handle = anchor.register_forward_hook(add_evidence)
        try:
            return net(x,tau,global_cond=global_cond)
        finally:
            handle.remove()
    return velocity


def conditioning(model, site, features, idx, case):
    """Hold other channels fixed. Validation swaps use matched observed streams."""
    if case not in CASES:
        raise ValueError(case)
    other_layout, other_mass = paired_indices(idx)
    c = features["cond"][other_mass if case == "proprio" else idx]
    v = features["video"][(other_layout if case == "video" else idx)//(2*STEPS)]
    mem = model["memory"].project(v.float())
    toc = features["touch"]
    res = toc[other_mass if case in ("residual","touch") else idx].float()
    query = None
    if case in ("residual","query"):
        query = toc[other_mass if case == "query" else idx].float()
    if site in LOOP_SITES:
        # The existing K=4 model is query-only. There is no direct tactile branch.
        z = res if query is None else query
        def velocity(x, tau, global_cond):
            return model["net"](x,tau,z,mem,global_cond)
        return c,velocity
    return c,bind(model,site,res,mem,query=query)


def direction(pred, refs, opposite):
    """Normalized projection onto the line joining the paired expert commands.

    The matching expert gives +1, opposite layout gives -1, midpoint gives 0.
    Only use at handoff. Later commands start from different states.
    """
    p, a, b = (np.asarray(x,dtype="d")[...,:7] for x in (pred,refs,opposite))
    d = a-b
    denom = np.square(d).sum((-1,-2))
    if np.any(denom < 1e-9):
        raise ValueError("opposite directions must be distinguishable")
    return ((2*p-a-b)*d).sum((-1,-2))/denom


def first_score(pred,y):
    if len(y)%4 or pred.shape[1:] != y.shape:
        raise ValueError("incomplete factorial")
    opp = y[np.arange(len(y)) ^ 2]
    proj = direction(pred,y,opp)
    hit = proj > 0
    paired = hit.reshape(len(pred),-1,2,2).all(2)
    mse = np.square(pred[...,:7].astype("d")-y[None,...,:7]).mean((-2,-1))*1e6
    return dict(rmse_mrad=float(np.sqrt(mse.mean())), mse_mrad2=float(mse.mean()),
                correct=float(hit.mean()), both_layouts=float(paired.mean()),
                projection=float(proj.mean()), projection_by_group=proj.reshape(len(pred),-1,4).mean((0,2)).tolist(),
                mse_by_group=mse.reshape(len(pred),-1,4).mean((0,2)).tolist(),
                correct_by_group=hit.reshape(len(pred),-1,4).mean((0,2)).tolist())


def sources():
    out = {**source_hashes(), **hashes_for_readout()}
    for p in ["scripts/casr_crossed_data.py", "scripts/train_casr_crossed.py",
              "scripts/eval_openvitac_retrieval.py", "scripts/openvitac_fm.py", "tacloop/splits.py"]:
        out[p] = sha(ROOT/p)
    return out


def switches(objective):
    """Return quartet sampling, zero-time, shared Gaussian, interaction penalty."""
    if objective == "fm":
        return False,False,False,False
    if objective == "iid_zero":
        return False,True,False,False
    if objective == "factorial":
        return True,True,True,True
    if objective not in COMPONENTS:
        raise ValueError("invalid training objective")
    return (True, *(v=="1" for v in objective[-3:]))


def trial_plan(spec, cache, site, mode, seed, pilot, objective="fm", fit_long=False):
    cfg = dict(site=site, mode=mode, seed=seed, batch=BATCH, steps=600 if pilot and not fit_long else 2500,
               objective=objective,
               lr=2e-4, midpoint=MIDPOINT, draws=DRAWS, pilot=pilot, horizon=HORIZON)
    if site in LOOP_SITES:
        if mode != "query":
            raise ValueError("loop control uses the original K=4 query-only backbone")
        cfg.update(loops=4, read_mode=site.split("_")[1])
    sampling = "half handoffs, half uniform later windows, streams seed+1000/2000/3000"
    if objective == "factorial":
        sampling += ", 32 handoffs paired at tau=0"
    elif objective != "fm":
        sampling += ", first 32 handoffs: quartet,zero,share,interaction=" + str(switches(objective))
    return dict(config=cfg, config_sha256=digest(cfg), split=spec["split"],
                split_sha256=spec["split_sha256"], data_sha256=spec["data_sha256"],
                feature_sha256=sha(cache/"complete.json"), train=spec["train"], seed=seed,
                source_sha256=sources(), target="actual 60 Hz expert commands at +1 through +16",
                sampling=sampling,
                evaluation="noise 0-3 shared within geometry at matching decision, paired across arms")


def verify_plan(manifest, plan):
    """Accept only the pinned pre-ablation trainer for legacy SIM-10/11 reports."""
    expected = dict(plan)
    key = "scripts/train_casr_crossed.py"
    if (plan["config"]["objective"] in ("fm","factorial") and
            plan["config"]["site"] in SITES and
            manifest["source_sha256"].get(key) == ORIGINAL_TRAINER):
        expected["source_sha256"] = {**plan["source_sha256"],key:ORIGINAL_TRAINER}
    if any(manifest[k] != v for k,v in expected.items()):
        raise ValueError("training manifest differs from the expected protocol")


def first_and_later(ntrain, generator, dev):
    # Handoff deserves a full half of each minibatch. The later 32 windows
    # have visible motion and could otherwise dominate the binding decision.
    scene = torch.randint(ntrain//STEPS,(BATCH,),generator=generator,device=dev)
    idx = scene*STEPS
    idx[BATCH//2:] += torch.randint(1,STEPS,(BATCH//2,),generator=generator,device=dev)
    return idx


def cross_component(error):
    """Orthogonal interaction of two layouts and two masses, in recording order."""
    e = error.reshape(-1,2,2,*error.shape[1:])
    return (e[:,0,0] - e[:,0,1] - e[:,1,0] + e[:,1,1]) * .25


def pair_origins(idx, eps, tau, objective="factorial"):
    """Change only the requested factors. Draw counts and RNG streams never change."""
    group,zero,share,penalty = switches(objective)
    n = BATCH // 4
    if group:
        scene = idx[:n:4] // PER_GROUP
        idx[:n] = (scene[:,None]*PER_GROUP + torch.arange(4,device=idx.device)*STEPS).flatten()
    if share:
        eps[:n] = eps[:n:4].repeat_interleave(4,dim=0)
    if zero:
        tau[:n] = 0
    return n if penalty else 0


def factorial_loss(velocity, c, target, eps, tau, n):
    """Ordinary velocity matching plus the paired interaction at the noise origin."""
    x = torch.lerp(eps,target,tau[:,None,None])
    error = velocity(x,tau,global_cond=c).float() - (target-eps)
    return error.square().mean() + cross_component(error[:n,:,:7]).square().mean()


def eval_noise(n, dev, seed):
    if n % PER_GROUP:
        raise ValueError("incomplete scene group")
    z = torch.randn(n//PER_GROUP,1,STEPS,HORIZON,8,device=dev,
                    generator=torch.Generator(device=dev).manual_seed(seed))
    return z.expand(-1,4,-1,-1,-1).reshape(n,HORIZON,8)


@torch.inference_mode()
def evaluate(model, site, inputs, y, norm, start, end, out, pilot):
    model.eval()
    dev = inputs["cond"].device
    idx = torch.arange(start,end,device=dev)
    ref = y[start:end]
    preds = {k:[] for k in CASES}
    allsteps = []
    follow = torch.arange(len(idx),device=dev)%STEPS != 0
    rest = idx[follow]
    for s in range(DRAWS):
        noise = eval_noise(len(idx),dev,s)
        for case in CASES:
            c, vel = conditioning(model,site,inputs,idx[::STEPS],case)
            pred = sample(vel,c,noise[::STEPS],MIDPOINT)*norm["ys"]+norm["ym"]
            preds[case].append(pred.cpu().numpy())
        complete = np.empty_like(ref)
        complete[::STEPS] = preds["native"][-1]
        future = []
        for i in range(0,len(rest),512):
            sl = slice(i,i+512)
            c,vel = conditioning(model,site,inputs,rest[sl],"native")
            pred = sample(vel,c,noise[follow][sl],MIDPOINT)*norm["ys"]+norm["ym"]
            future.append(pred.cpu().numpy())
        complete[follow.cpu().numpy()] = np.concatenate(future)
        allsteps.append(complete)
    preds = {k:np.stack(v) for k,v in preds.items()}
    casr = model["net"].casr if site in LOOP_SITES else model["casr"]
    if not casr.uses_tactile_query:
        np.testing.assert_array_equal(preds["native"],preds["query"])
    if not casr.uses_tactile_residual:
        np.testing.assert_array_equal(preds["native"],preds["residual"])
        np.testing.assert_array_equal(preds["query"],preds["touch"])
    target = ref[::STEPS]
    np.testing.assert_allclose(preds["video"],preds["native"][:,np.arange(len(target))^2],
                               atol=1e-5,rtol=1e-5)
    stat = {k:first_score(v,target) for k,v in preds.items()}
    for v in stat.values():
        v["excess_mse_mrad2"] = v["mse_mrad2"] - stat["native"]["mse_mrad2"]
    allsteps = np.stack(allsteps)
    label = "train8" if pilot else "val"
    full = scores(allsteps,ref)
    save_arrays(out/f"{label}.npz",future=ref,all_pred=allsteps,target=target,**preds)
    save_json(out/"metrics_dim.json",dict(all=full["per_dim"],first=scores(preds["native"],target)["per_dim"]))
    record = dict(split=label, groups=len(ref)//PER_GROUP, all=full, first=stat)
    save_json(out/f"eval_{label}.json",record)
    return record

def train(out, plan, spec, bank, dev):
    cfg = plan["config"]
    pilot, seed = cfg["pilot"], cfg["seed"]
    mode, site = cfg["mode"],cfg["site"]
    label = "train8" if pilot else "val"
    if out.exists():
        old = json.loads((out/"manifest.json").read_text())
        verify_plan(old,plan)
        complete = json.loads((out/"completed.json").read_text())
        for k,v in complete["sha256"].items():
            if sha(out/k) != v:
                raise ValueError(f"file changed {k}")
        print("Verified",out,flush=True)
        return
    start = time.monotonic()
    ntrain = spec["ntrain"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    stats = statistics(bank["condition"][:ntrain],bank["target"][:ntrain])
    model = build_readout("loop" if site in LOOP_SITES else mode,32,dev)
    if site in LOOP_SITES:
        model["net"].read_mode = cfg["read_mode"]
    nparams = sum(p.numel() for p in model.parameters())
    revision = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip()
    out.mkdir(exist_ok=False,parents=True)
    save_json(out/"manifest.json",dict(**plan,git=revision,params=nparams,device=torch.cuda.get_device_name(dev),
                 torch=str(torch.__version__),ntrain=ntrain,eval_group_names=spec["groups"] if pilot
                 else spec["split"]["val"]))
    norm = {k:torch.as_tensor(v,device=dev) for k,v in stats.items()}
    inputs = {k:torch.as_tensor(bank[k],device=dev) for k in ["video","touch"]}
    inputs["cond"] = (torch.as_tensor(bank["condition"],device=dev)-norm["cm"])/norm["cs"]
    y = (torch.as_tensor(bank["target"][:ntrain], device=dev)-norm["ym"])/norm["ys"]
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.01,fused=True)
    rng,rz,rt = [torch.Generator(device=dev).manual_seed(seed+k) for k in (1000,2000,3000)]
    steps = cfg["steps"]
    rolling = torch.zeros((),device=dev)
    warm = min(250,steps//10)
    last = 0
    model.train()
    print("Training",out.name,steps,"steps",nparams,"params",flush=True)
    with (out/"progress.jsonl").open("x") as f:
        for step in range(1,steps+1):
            frac = max(0,(step-warm)/(steps-warm))
            rate = cfg["lr"]*min(1,step/warm)*(.05+.95*(1+math.cos(math.pi*frac))/2)
            opt.param_groups[0]["lr"] = rate
            idx = first_and_later(ntrain,rng,dev)
            eps = torch.randn((BATCH,HORIZON,8),generator=rz,device=dev)
            tau = torch.rand(BATCH,device=dev,generator=rt)
            n = pair_origins(idx,eps,tau,cfg["objective"])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                c,vel = conditioning(model,site,inputs,idx,"native")
                value = (factorial_loss(vel,c,y[idx],eps,tau,n) if n
                         else loss(vel,c,y[idx],eps,tau))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            rolling += value.detach()
            if step == 1 or step % (steps//5) == 0:
                rec = dict(step=step,loss=rolling.item()/(step-last),seconds=time.monotonic()-start,lr=rate)
                print(json.dumps(rec,allow_nan=False),file=f,flush=True)
                print(out.name,"step",step,"loss",round(rec["loss"],6),flush=True)
                last = step
                rolling.zero_()
    with (out/"policy.pt").open("xb") as f:
        torch.save(dict(state_dict=model.state_dict(),norm={k:v.cpu() for k,v in norm.items()},
                        config=cfg,code=plan["source_sha256"],feature_sha256=plan["feature_sha256"],
                        split_sha256=plan["split_sha256"]),f)
    a = 0 if pilot else ntrain
    b = ntrain if pilot else len(bank["target"])
    report = evaluate(model,site,inputs,bank["target"],norm,a,b,out,pilot)
    files = ["manifest.json","policy.pt",f"{label}.npz",f"eval_{label}.json","metrics_dim.json"]
    save_json(out/"completed.json",dict(sha256={f:sha(out/f) for f in files},
                                         seconds=time.monotonic()-start))
    stat = report["first"]
    print("RESULT",out.name, label,
          "mrad",round(stat["native"]["rmse_mrad"],3),
          "correct",round(stat["native"]["correct"],3),
          "query swap",round(stat["query"]["excess_mse_mrad2"],3),
          "direct swap",round(stat["residual"]["excess_mse_mrad2"],3),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--pilot",action="store_true",help="training-only feasibility, first 8 groups")
    parser.add_argument("--fit-long",action="store_true",help="use the full 2500 steps in the train-only pilot")
    parser.add_argument("--objective",choices=("fm","factorial")+COMPONENTS,default="fm")
    parser.add_argument("--sites",choices=SITES+LOOP_SITES,nargs="+",default=SITES)
    parser.add_argument("--study",action="store_true",
                        help="3-seed SIM-12 grid, including missing baseline and K=4 controls")
    parser.add_argument("--modes",choices=MODES+CONTROLS,nargs="+",default=MODES)
    parser.add_argument("--seeds",choices=SEEDS,nargs="+",type=int)
    parser.add_argument("--device",default="cuda:0")
    a = parser.parse_args()
    if not a.name.replace("_","").isalnum():
        parser.error("invalid run name")
    if a.pilot and a.seeds and a.seeds != [0]:
        parser.error("pilot uses one seed")
    if a.fit_long and not a.pilot:
        parser.error("fit-long is a training-only option")
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    base = a.root/"models"/a.name
    if a.study:
        if a.pilot or a.seeds or a.objective != "fm" or a.sites != SITES or a.modes != MODES:
            parser.error("the study has a fixed protocol")
        cache = a.root/"models"/"factorial"/"cache"
        spec,bank = read_features(cache,False)
        # Existing SIM-10/11 runs are read and verified, never copied or replaced.
        for objective in ("factorial","fm")+COMPONENTS:
            for seed in SEEDS:
                sites = SITES + (LOOP_SITES if objective=="factorial" else ())
                for site in sites:
                    modes = ("query",) if site in LOOP_SITES else MODES+("query",)
                    for mode in modes:
                        plan = trial_plan(spec,cache,site,mode,seed,False,objective)
                        legacy = a.root/"models"/objective/f"{site}_{mode}_s{seed}"
                        path = (legacy if objective in ("fm","factorial") and legacy.is_dir()
                                else base/objective/legacy.name)
                        print("Condition",objective,path,flush=True)
                        train(path,plan,spec,bank,dev)
                        gc.collect()
                        torch.cuda.empty_cache()
        return
    cache = base/"cache"
    if not cache.exists():
        prepare(a.root,cache,a.pilot,dev)
        gc.collect()
        torch.cuda.empty_cache()
    spec,bank = read_features(cache,a.pilot)
    for seed in a.seeds or ([0] if a.pilot else SEEDS):
        for site in a.sites:
            for mode in a.modes:
                plan = trial_plan(spec,cache,site,mode,seed,a.pilot,a.objective,a.fit_long)
                train(base/f"{site}_{mode}_s{seed}",plan,spec,bank,dev)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
