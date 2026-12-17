"""Causal localization of the first post-lift decision on paired scenes.

Use only after training. Replace keys or values with their corresponding tokens
from the physically reversed scene. Keep hidden state fixed for the initial
attention comparison, and rerun the entire flow for downstream errors.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from casr_crossed_data import STEPS, read_features
from openvitac_fm import sample, sha
from openvitac_readout import build_readout
from train_casr_crossed import (DRAWS, MIDPOINT, SEEDS, bind, eval_noise, first_score,
                                trial_plan, verify_plan)

CASES = ("native","key","value","both","mask_goal","mask_foil","mask_both")


def plate_mask(side):
    """True = keep. Head bottom inner cells and mirrored wrist top corners."""
    if side.ndim != 1 or not torch.all((side == 0)|(side == 1)):
        raise ValueError("invalid sides")
    head = 13 + side
    wrist = 32 + 3*(1-side)
    slots = torch.stack([head, head+16, wrist, wrist+16],dim=1)
    return torch.ones((len(side),64),device=side.device,dtype=torch.bool).scatter_(1,slots,False)


@contextmanager
def intervene(casr, other_memory, side, case):
    if casr.training or case not in CASES:
        raise ValueError("only trained readouts in eval mode")
    handles = []
    try:
        if case in ("key","value","both"):
            alternative = casr.norm_m(other_memory)
            def replace(module, args):
                return (alternative,)
            if case in ("key","both"):
                handles.append(casr.k_vid.register_forward_pre_hook(replace))
            if case in ("value","both"):
                handles.append(casr.v_vid.register_forward_pre_hook(replace))
        elif case.startswith("mask_"):
            mask = plate_mask(1-side if case=="mask_foil" else side)
            if case == "mask_both":
                mask = mask & plate_mask(1-side)
            def apply_mask(module,args,kwargs):
                if len(args) >= 4:  # LoopedFlowTransformer passes mem_mask positionally.
                    if args[3] is not None:
                        raise ValueError("unexpected pre-existing mask in crossed control")
                    return (*args[:3],mask,*args[4:]),kwargs
                return args,dict(kwargs,mem_mask=mask)
            handles.append(casr.register_forward_pre_hook(apply_mask,with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def attention_stats(native, alternate, side):
    """Probabilities in the first forward, before a single integration step."""
    a = native.float()
    b = alternate.float()
    tv = .5*(a-b).abs().sum(-1).mean((1,2))
    def score(weights, left):
        return (weights*(~plate_mask(left))[:,None,None,:]).sum(-1).mean((1,2))
    goal = score(a,side)
    foil = score(a,1-side)
    diff = (goal-foil)-(score(b,side)-score(b,1-side))
    return torch.stack([tv,goal,foil,diff],dim=-1)


@torch.inference_mode()
def probe(net, norm, inputs, count):
    c = (inputs["condition"] - norm["cm"])/norm["cs"]
    mem = net["memory"].project(inputs["video"].float()).repeat_interleave(2,0)
    z = inputs["touch"].float()
    idx = torch.arange(len(c),device=c.device)
    # Recorded order within a group: original heavy, original light, swapped heavy, swapped light.
    side = ((idx//2)^idx)%2
    if len(c) != 4*count or len(mem)!=len(c):
        raise ValueError("incomplete factorial")
    vel = bind(net,"input",z,mem)
    casr = net["casr"]
    records = {k:[] for k in CASES}
    diagnostics = []
    maps = []
    for seed in range(DRAWS):
        eps = eval_noise(count*STEPS*4,c.device,seed)[::STEPS]
        # In the input variant the hook runs directly on the projected noise.
        h = net["net"].input_proj(eps)
        _,a = casr(h,z,mem,return_attn=True)
        _,b = casr(h,z[idx^1],mem,return_attn=True)
        attention = attention_stats(a["video"],b["video"],side)
        diagnostics.append(attention.cpu().numpy())
        maps.append(a["video"].mean((1,2)).cpu().numpy())
        for case in CASES:
            with intervene(casr,mem[idx^2],side,case):
                pred = sample(vel,c,eps,MIDPOINT)*norm["ys"]+norm["ym"]
            records[case].append(pred.cpu().numpy())
    return {k:np.stack(v) for k,v in records.items()},np.stack(diagnostics),np.stack(maps)


def one(base, spec, bank, mode, seed, pilot, dev):
    run = base/f"input_{mode}_s{seed}"
    done = json.loads((run/"completed.json").read_text())["sha256"]
    for k,v in done.items():
        if sha(run/k) != v:
            raise ValueError(f"changed run {run} {k}")
    manifest = json.loads((run/"manifest.json").read_text())
    plan = trial_plan(spec,base/"cache","input",mode,seed,pilot,"factorial",pilot)
    verify_plan(manifest,plan)
    ck = torch.load(run/"policy.pt",map_location="cpu",weights_only=True)
    if (ck["config"] != manifest["config"] or ck["code"] != manifest["source_sha256"] or
            ck["feature_sha256"] != plan["feature_sha256"]):
        raise ValueError("unexpected model")
    net = build_readout(mode,32,dev)
    net.load_state_dict(ck["state_dict"],strict=True)
    net.eval()
    start = 0 if pilot else spec["ntrain"]
    norm = {k:v.to(dev) for k,v in ck["norm"].items()}
    inputs = {k:torch.as_tensor(bank[k][start::STEPS],device=dev) for k in ("condition","touch")}
    inputs["video"] = torch.as_tensor(bank["video"][start//(STEPS*2):],device=dev)
    groups = spec["train"] if pilot else spec["split"]["val"]
    preds,diag,maps = probe(net,norm,inputs,len(groups))
    with np.load(run/("train8.npz" if pilot else "val.npz"),allow_pickle=False) as old:
        np.testing.assert_allclose(preds["native"],old["native"],atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(preds["both"],old["video"],atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(bank["target"][start::STEPS],old["target"])
    if mode == "parallel":
        np.testing.assert_array_equal(diag[:,:,[0,3]],0)
    return dict(**preds,diagnostics=diag,attention=maps), done["policy.pt"]

def summarize(rows,target):
    from report_casr_crossed import crossed_interval
    effects = {}
    mse = {}
    for k in CASES:
        samples = np.stack([r[k] for r in rows])
        p = np.concatenate(samples)
        metric = first_score(p,target)
        per_trial = np.square(samples[...,:7].astype("d") - target[...,:7]).mean((-1,-2))*1e6
        mse[k] = per_trial.reshape(len(rows),DRAWS,-1,4).mean((1,3))
        metric["excess"] = crossed_interval(mse[k]-mse["native"])
        effects[k] = metric
    attn = np.stack([r["diagnostics"] for r in rows])
    means = attn.reshape(len(rows),DRAWS,-1,4,4).mean((1,3))
    diagnostics = {k:crossed_interval(means[:,:,i]) for i,k in enumerate(
                   ["tv","goal_mass","foil_mass","tactile_goal_interaction"])}
    return dict(effects=effects,attention=diagnostics,
                goal_minus_foil_mse=crossed_interval(mse["mask_goal"]-mse["mask_foil"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    dest = a.base/"localization"
    dest.mkdir(exist_ok=False)
    dev = torch.device("cuda:0")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    spec,bank = read_features(a.base/"cache",a.pilot)
    stats = {}
    files = {}
    start = 0 if a.pilot else spec["ntrain"]
    target = bank["target"][start::STEPS]
    for mode in (["query"] if a.pilot else ["parallel","hybrid","query"]):
        runs = []
        for seed in ([0] if a.pilot else SEEDS):
            obs,weight = one(a.base,spec,bank,mode,seed,a.pilot,dev)
            name = dest/f"{mode}_s{seed}.npz"
            save_arrays(name,**obs,target=target)
            files[name.name] = dict(sha256=sha(name),weights=weight)
            runs.append(obs)
            gc.collect()
            torch.cuda.empty_cache()
        record = summarize(runs,target)
        stats[mode] = record
        print(mode,"first-decision RMSE (mrad)",{k:round(v["rmse_mrad"],3)
              for k,v in record["effects"].items()},flush=True)
        print("initial read",{k:round(v["mean"],6) for k,v in record["attention"].items()},flush=True)
    save_json(dest/"summary.json",dict(trials=stats,files=files,pilot=a.pilot,source=sha(__file__),
                 units="mrad, mrad^2, probability mass",split="train8" if a.pilot else "val"))


if __name__ == "__main__":
    main()
