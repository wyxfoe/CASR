"""Exact linear decomposition of the archived cond_embed. No model inputs are changed."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from fm_boundary_audit import U, TASK, FM, checksum, validate, js, protocol, table, save_json, physical_condition
from fm_vision_probe import FINGER


def decompose(w,b,current,reset):
    ix=np.array(FINGER)
    other=np.setdiff1d(np.arange(32),ix)
    change=current-reset
    f=w[:,ix]@change[ix]
    r=w[:,other]@change[other]
    delta=w@current+b-(w@reset+b)
    np.testing.assert_allclose(f+r,delta,rtol=0,atol=1e-8)
    return dict(embed_norm=np.linalg.norm(w@current+b),delta_norm=np.linalg.norm(delta),
            finger_lag_delta_norm=np.linalg.norm(f),remaining_delta_norm=np.linalg.norm(r),
            finger_dot_direction=float(f@delta/(delta@delta)) if np.linalg.norm(delta)>0 else None)


def run(root,names,out):
    x=js(root/"training_reference/training.json")[TASK]
    cache=U/"unidev01"/"cache"/TASK
    z=[]
    for ep in protocol(U)["train"]:
        with np.load(cache/(ep+".npz")) as s:
            z.append((s["cond"]-np.array(x["cm"],"f"))/np.array(x["cs"],"f"))
    z=np.concatenate(z).astype(float)
    validate(z.shape==(515,32),"training windows")
    rows=[]
    for policy in FM:
        ck=U/"unidev01"/"policy"/TASK/(policy+"_s0")/"policy.pt"
        validate(checksum(ck)==x["weights"][policy],"model")
        weights=torch.load(ck,map_location="cpu",weights_only=True)["state"]
        w=weights["net.cond_embed.weight"].numpy().astype(float)
        b=weights["net.cond_embed.bias"].numpy().astype(float)
        scale=np.linalg.norm(z@w.T+b,axis=1)
        for src in ["control02"]+(names if policy=="vision" else []):
            for seed in range(8800,8805):
                with np.load(U/"output"/src/f"{seed}_{policy}"/"trajectory.npz") as item:
                    c=physical_condition(item["q"][:17],False)
                xs=((c[::8]-np.array(x["cm"],"f"))/np.array(x["cs"],"f")).astype(float)
                if src!="control02":
                    for i in range(len(xs)):
                        with np.load(root/src/f"{seed}_{i*8}.npz") as y:
                            np.testing.assert_array_equal(xs[i],y["x_native"][0])
                            xs[i]=y["x"][0]
                for i in range(len(xs)):
                    r=decompose(w,b,xs[i],xs[0])
                    rows.append(dict(group=src,policy=policy,scene=seed,t=i*8,training_max=scale.max(),
                        training_p50=np.median(scale),relative_to_training_max=r["embed_norm"]/scale.max(),**r))
    out.mkdir(parents=True,exist_ok=False)
    table(out/"conditioning.csv",rows)
    save_json(out/"manifest.json",dict(script=checksum(__file__),weights=x["weights"],groups=names,
        method="float64 matrix arithmetic on real float32 conditions and weights. Not a norm sum or an effect fraction.",
        csv=checksum(out/"conditioning.csv")))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--names",nargs="*",default=[])
    opt=a.parse_args()
    run(opt.root,opt.names,opt.out)
