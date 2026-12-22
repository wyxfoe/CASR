"""Same 64 addresses, ablate only the content available at each camera, time or patch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from casr_crossed_data import encode_video
from collect_casr_challenge import GROUPS
from eval_casr_challenge import Frozen,check,load_challenge,read,swaps
from openvitac_fm import ROOT,digest,sha
from openvitac_readout import build_readout
from report_casr_crossed import combine,crossed_interval
from report_codes_crossed import check_structural_nulls
from train_casr_crossed import CASES,DRAWS,SEEDS,train,trial_plan,verify_plan

VIEWS = {"full":(),"time_mean":(2,),"space_mean":(3,),"global_mean":(1,2,3)}
ARMS = ("query","parallel")


def content(tokens,view):
    """Average before projection and before adding positional embeddings."""
    x = np.asarray(tokens)
    if x.ndim!=3 or x.shape[1]!=64 or not np.isfinite(x).all():
        raise ValueError("need 2 x 2 x 16 finite contextual descriptors")
    if view=="full":
        return x
    original = x.reshape(len(x),2,2,16,-1)
    mean = original.mean(axis=VIEWS[view],keepdims=True,dtype=np.float32)
    return np.broadcast_to(mean,original.shape).reshape(x.shape).astype(x.dtype,copy=True)


@torch.no_grad()
def prepare(root,cohort,out):
    dev = torch.device("cuda:0")
    f = Frozen(root,dev)
    clips,c,y,pads,visible,checks = load_challenge(cohort/"expert")
    video = torch.cat([encode_video(f.vm,ch,dev) for ch in np.array_split(clips,len(clips)//2)])
    out.mkdir(exist_ok=False,parents=True)
    save_json(out/"original.json",f.spec)
    save_arrays(out/"common.npz",video=f.bank["video"],target=f.bank["target"],
                condition=f.bank["condition"],extra_video=video.cpu().numpy(),extra_c=c,extra_y=y)
    encoders = {}
    for seed in SEEDS:
        f.load_seed(seed)
        encoders[str(seed)] = sha(f.folder/"encoders/shared"/f"s{seed}"/"ae.pt")
        save_arrays(out/f"touch_s{seed}.npz",touch=f.views["ae"],extra_z=f.touch(pads).cpu().numpy())
    check(set(f.spec["groups"]).isdisjoint(GROUPS),"overlapping geometries")
    save_json(out/"complete.json",dict(files={p.name:sha(p) for p in sorted(out.iterdir())},
              original=sha(f.cache/"complete.json"),encoders=encoders,extra=checks,visible=visible,
              geometries=GROUPS,source=sha(__file__),arms=ARMS,views=list(VIEWS),
              protocol="Frozen SIM-14 features. No change to splits, addresses, objective or action labels."))
    print("WROTE",out,len(c),flush=True)


def load(cache):
    meta = read(cache/"complete.json")
    check(meta["source"]==sha(__file__) and meta["geometries"]==list(GROUPS)
          and meta["views"]==list(VIEWS) and meta["arms"]==list(ARMS)
          and all(sha(cache/k)==h for k,h in meta["files"].items()),"inconsistent features")
    spec = read(cache/"original.json")
    check(set(spec["groups"]).isdisjoint(GROUPS) and len(spec["train"])==24
          and len(spec["split"]["val"])==3 and digest(spec["split"])==spec["split_sha256"],
          "changed data split")
    with np.load(cache/"common.npz") as z:
        common = dict(z)
    return spec,common


def recipe(cache,spec,arm,seed,view):
    plan = trial_plan(spec,cache,"block1",arm,seed,False,"factorial")
    cfg = plan["config"]
    cfg.update(memory_content=view,representation="ae",tactile_fit="shared simulation, frozen")
    plan["config_sha256"] = digest(cfg)
    plan["source_sha256"]["scripts/casr_memory.py"] = sha(__file__)
    return plan


def fit(cache,out,view):
    spec,data = load(cache)
    dev = torch.device("cuda:0")
    proxy = SimpleNamespace(device=dev)
    video = content(data["video"],view)
    extra = torch.as_tensor(content(data["extra_video"],view),device=dev)
    for seed in SEEDS:
        with np.load(cache/f"touch_s{seed}.npz") as z:
            bank = dict(condition=data["condition"],target=data["target"],video=video,touch=z["touch"])
            new = torch.as_tensor(z["extra_z"],device=dev)
        for arm in ARMS:
            dst = out/view/f"{arm}_s{seed}"
            plan = recipe(cache,spec,arm,seed,view)
            train(dst,plan,spec,bank,dev)
            ck = torch.load(dst/"policy.pt",map_location="cpu",weights_only=True)
            model = build_readout(arm,32,dev)
            model.load_state_dict(ck["state_dict"],strict=True)
            norm = {k:x.to(dev) for k,x in ck["norm"].items()}
            predictions,_ = swaps(proxy,model.eval(),norm,arm,data["extra_c"],extra,new)
            save_arrays(dst/"challenge.npz",target=data["extra_y"],**predictions)
            save_json(dst/"verified.json",dict(weights=sha(dst/"policy.pt"),
                      heldout_dev=sha(dst/"challenge.npz"),progress=sha(dst/"progress.jsonl")))
            del model,ck
            print("VERIFIED",view,seed,arm,flush=True)


def report(cache,out,record):
    spec,data = load(cache)
    ledger,rows,loss = {},{},{}
    for view in VIEWS:
        for arm in ARMS:
            runs = []
            for seed in SEEDS:
                folder = out/view/f"{arm}_s{seed}"
                m = read(folder/"manifest.json")
                verify_plan(m,recipe(cache,spec,arm,seed,view))
                done = read(folder/"completed.json")
                files = done["sha256"]
                marker = read(folder/"verified.json")
                check(m["params"]==23149577 and all(sha(folder/k)==h for k,h in files.items())
                      and marker["weights"]==files["policy.pt"] and marker["progress"]==sha(folder/"progress.jsonl")
                      and marker["heldout_dev"]==sha(folder/"challenge.npz"),"missing artifacts")
                log = [json.loads(s) for s in (folder/"progress.jsonl").read_text().splitlines()]
                check(log[-1]["step"]==2500 and np.isfinite([r["loss"] for r in log]).all(),"bad loss")
                with np.load(folder/"challenge.npz") as z:
                    np.testing.assert_array_equal(z["target"],data["extra_y"])
                    values = {k:z[k] for k in CASES}
                    check(all(x.shape==(DRAWS,*data["extra_y"].shape) for x in values.values()),"draws")
                    check_structural_nulls(values,arm)
                    runs.append(values)
                ledger[str(folder.relative_to(out))] = dict(**marker,git=m["git"],plan=files["manifest.json"])
            key = view+"/"+arm
            rows[key],loss[key] = combine(runs,data["extra_y"])
            print(key,rows[key]["native"]["rmse_mrad"],rows[key]["native"]["both_layouts"],flush=True)
    diff = {k+" minus full/"+k.split("/")[1]:crossed_interval(x-loss["full/"+k.split("/")[1]])
            for k,x in loss.items() if not k.startswith("full/")}
    for view in VIEWS:
        diff[view+" query minus parallel"] = crossed_interval(loss[view+"/query"]-loss[view+"/parallel"])
    save_json(record,dict(models=rows,contrasts_mrad2=diff,ledger=ledger,cache=sha(cache/"complete.json"),
              repetitions=dict(geometries=len(GROUPS),masses=2,training_seeds=len(SEEDS),draws=DRAWS),
              scope="Exploratory development on the same 12 M02 geometries, post hoc matched retraining.",
              resampling="2000 crossed training seed and geometry bootstrap draws.",
              averaging="Frozen contextual tokens averaged before adding the 64 learned addresses."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("prepare","fit","report"))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--root",type=Path)
    p.add_argument("--cohort",type=Path)
    p.add_argument("--view",choices=VIEWS)
    p.add_argument("--out",type=Path)
    p.add_argument("--record",type=Path)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if a.op=="prepare":
        prepare(a.root,a.cohort,a.cache)
    elif a.op=="fit":
        fit(a.cache,a.out,a.view)
    else:
        report(a.cache,a.out,a.record)


if __name__=="__main__":
    main()
