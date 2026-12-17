"""Verify SIM-12 and test addressing and repeated reading on frozen weights."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_json, save_arrays
from casr_crossed_data import read_features, STEPS
from openvitac_fm import sample, sha, scores
from openvitac_readout import build_readout
from probe_casr_crossed import intervene
from report_casr_crossed import verified_run, combine, crossed_interval
from train_casr_crossed import (SEEDS, SITES, LOOP_SITES, MODES, DRAWS,
                                MIDPOINT, switches, first_score, eval_noise, conditioning)

OBJECTIVES = ("fm","iid_zero","group000","group010","group001","group011",
              "group100","group110","group101","factorial")


def locations(root, objective, site, mode, seed):
    name = f"{site}_{mode}_s{seed}"
    legacy = root.parent/objective/name
    new = root/objective/name
    if legacy.exists() and new.exists():
        raise ValueError(f"duplicate results for {name}")
    return legacy if legacy.exists() else new


@contextmanager
def intervention(net,site,memory,side,kind):
    loop = site in LOOP_SITES
    layer = net["net"].casr if loop else net["casr"]
    if kind=="flip_read":
        if not loop:
            raise ValueError("read swap requires a loop model")
        old = net["net"].read_mode
        net["net"].read_mode = {"fixed":"refresh","refresh":"fixed"}[old]
        try:
            yield
        finally:
            net["net"].read_mode = old
    elif kind=="uniform":
        # Suppress all address scores while retaining the same memory values.
        h = layer.q_vid.register_forward_hook(lambda _m,_args,q: torch.zeros_like(q))
        try:
            yield
        finally:
            h.remove()
    else:
        with intervene(layer,memory,side,kind):
            yield


def probe_run(path,manifest,data,bank,nt,device):
    cfg = manifest["config"]
    mode,site = cfg["mode"],cfg["site"]
    ck = torch.load(path/"policy.pt",map_location="cpu",weights_only=True)
    if (ck["config"]!=cfg or ck["code"]!=manifest["source_sha256"] or
        ck["feature_sha256"]!=manifest["feature_sha256"] or ck["split_sha256"]!=manifest["split_sha256"]):
        raise ValueError("checkpoint and manifest differ")
    loop = site in LOOP_SITES
    net = build_readout("loop" if loop else mode,32,device)
    net.load_state_dict(ck["state_dict"],strict=True)
    net.eval()
    if loop:
        net["net"].read_mode = cfg["read_mode"]
    torch.set_float32_matmul_precision("high")
    norm = {k:v.to(device) for k,v in ck["norm"].items()}
    inputs = {k:torch.as_tensor(bank[k],device=device) for k in ("video","touch")}
    inputs["cond"] = (torch.as_tensor(bank["condition"],device=device)-norm["cm"])/norm["cs"]
    return replay(net,site,inputs,nt,norm,data,device)


@torch.inference_mode()
def replay(net,site,inputs,nt,norm,data,device):
    # Preserve construction and the size/order of the original projection GEMMs.
    frames = torch.arange(nt,len(inputs["cond"]),device=device)[::STEPS]
    c,vel = conditioning(net,site,inputs,frames,"native")
    mem = net["memory"].project(inputs["video"][frames//(STEPS*2)].float())
    idx = torch.arange(len(c),device=device)
    side = ((idx//2)^idx)%2
    keys = ["native","key","value","both","uniform","mask_goal","mask_foil"]
    if site in LOOP_SITES:
        keys.append("flip_read")
    cells = {k:[] for k in keys}
    for draw in range(DRAWS):
        eps = eval_noise(len(c)*STEPS,device,draw)[::STEPS]
        for kind in keys:
            with intervention(net,site,mem[idx^2],side,kind):
                pred = sample(vel,c,eps,MIDPOINT)*norm["ys"]+norm["ym"]
            cells[kind].append(pred.cpu().numpy())
    arrays = {k:np.stack(v) for k,v in cells.items()}
    np.testing.assert_allclose(arrays["native"],data["native"],atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(arrays["both"],data["video"],atol=1e-6,rtol=1e-6)
    return arrays


def by_group(pred,target):
    # seed x draw x scenario x step x action
    errors = np.square(pred[...,:7].astype("d")-target[...,:7]).mean((-1,-2))*1e6
    return errors.reshape(len(SEEDS),DRAWS,-1,4).mean((1,3))


def readout_summary(rows,y):
    values, errors = {},{}
    for k in rows[0]:
        p = np.stack([r[k] for r in rows])
        if not np.isfinite(p).all():
            raise ValueError("nonfinite probe")
        metric = first_score(np.concatenate(p),y)
        errors[k] = by_group(p,y)
        metric["excess_mrad2"] = crossed_interval(errors[k]-errors["native"])
        metric["rmse_by_seed"] = np.sqrt(errors[k].mean(1)).tolist()
        values[k] = metric
    values["mask_goal_minus_foil_mrad2"] = crossed_interval(errors["mask_goal"]-errors["mask_foil"])
    return values


def summarize(root, out, probe):
    cache = root.parent/"factorial"/"cache"
    spec,bank = read_features(cache,False)
    y = bank["target"][spec["ntrain"]::STEPS]
    out.mkdir(exist_ok=False,parents=True)
    metrics,errors,probes,checkpoints = {},{},{},{}
    rows = []
    if probe:
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        (out/"probes").mkdir()
    for obj in OBJECTIVES:
        metrics[obj],errors[obj] = {},{}
        for site in SITES+(LOOP_SITES if obj=="factorial" else ()):
            for mode in (("query",) if site in LOOP_SITES else MODES+("query",)):
                name = f"{site}_{mode}"
                runs,extra = [],[]
                for seed in SEEDS:
                    path = locations(root,obj,site,mode,seed)
                    data,m,ck = verified_run(path.parent,spec,bank,site,mode,seed,obj,cache)
                    np.testing.assert_allclose(data["video"],data["native"][:,np.arange(len(y))^2],
                                               atol=1e-5,rtol=1e-5)
                    if m["params"]!=(18042889 if site in LOOP_SITES else 23149577):
                        raise ValueError("backbone capacity changed")
                    checkpoints[str(path.relative_to(root.parent))] = (ck,m["device"])
                    runs.append(data)
                    if probe and obj=="factorial":
                        obs = probe_run(path,m,data,bank,spec["ntrain"],dev)
                        save_arrays(out/"probes"/f"{path.name}.npz",**obs,target=y)
                        extra.append(obs)
                stats,err = combine(runs,y)
                true = stats["native"]
                metrics[obj][name] = stats
                errors[obj][name] = err
                if extra:
                    probes[name] = readout_summary(extra,y)
                row = dict(protocol=obj,site=site,mode=mode,**dict(zip(
                      ("group","zero","shared","contrast"),map(int,switches(obj)))),
                      first_mrad=true["rmse_mrad"],both_of_72=round(72*true["both_layouts"]),
                      correct_of_144=round(144*true["correct"]),all_four_of_36=round(36*true["all_four"]),
                      **{f"seed{i}_mrad":v for i,v in enumerate(true["by_seed_rmse"])},
                      **{f"{k}_swap_mrad2":stats[k]["excess"]["mean"] for k in ("query","residual","video","proprio")},
                      all_mrad=scores(np.concatenate([v["all_pred"] for v in runs]),bank["target"][spec["ntrain"]:])["joint"]["chunk"]*1000)
                rows.append(row)
                print(obj,name,round(row["first_mrad"],3),row["both_of_72"],flush=True)
    if len(checkpoints)!=186 or len(set(m[1] for m in checkpoints.values()))!=1:
        raise ValueError("incomplete or mixed-device grid")
    comparisons = {}
    for mode in MODES+("query",):
        for site in SITES:
            k = f"{site}_{mode}"
            for control in ("fm","iid_zero","group110","group011","group101"):
                comparisons[f"{k}_{control}_minus_full"] = crossed_interval(errors[control][k]-errors["factorial"][k])
    ref = errors["factorial"]
    for a,b in [("loop_fixed_query","loop_refresh_query"),("block1_query","loop_refresh_query"),
                ("input_query","block1_query"),("block1_parallel","block1_query"),
                ("block1_parallel","block1_hybrid")]:
        comparisons[f"{a}_minus_{b}"] = crossed_interval(ref[a]-ref[b])
    with (out/"components.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_json(out/"summary.json",dict(groups=spec["split"]["val"],seeds=SEEDS,draws=DRAWS,
        checkpoints=checkpoints,checkpoint_count=len(checkpoints),arms=metrics,
        contrasts_mrad2=comparisons,probes=probes,source=sha(__file__),notes="3 independent validation geometries"))
    save_json(out/"contrasts.json",dict(contrasts_mrad2=comparisons,probes=probes,groups=spec["split"]["val"]))
    print("COMPLETE",len(checkpoints),len(rows),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--probe",action="store_true")
    args = parser.parse_args()
    summarize(args.root,args.out,args.probe)
