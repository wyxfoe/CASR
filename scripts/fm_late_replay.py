"""Audit residual rewrites in the five diagnostic logs. No new rollout or model update.

Case selection uses measured rewrites only. At each first and largest later rewrite,
compare the two archived requests for the same command. Keep raw sensory history fixed.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from fm_vision_probe import (FINGER, DRAW_COUNT, SEEDS, check, controlled, dump, host, integrate,
                             raw_inputs, read, save, sha)
from train_tacmind import noise
from univtac_data import TASK
from univtac_worker import Policies


def write(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def trace(model,norm,src,seed,t,out):
    with np.load(src/f"{seed}_{t}.npz") as f:
        c,n,vis,tact,flow=raw_inputs(model,{k:f[k] for k in ("rgb","touch","state")})
        x=controlled(c,n,"physical_zero")
        for name,ten in (("condition",c),("x",x),("vis",vis),("tact",tact)):
            np.testing.assert_array_equal(f[name],host(ten),err_msg=name)
        tmp={}
        for draw in range(DRAW_COUNT):
            z=noise(draw,TASK,seed,t).to("cuda")[None]
            y=integrate(flow,x,z,norm,track=draw==0)
            if draw==0:
                np.testing.assert_array_equal(f["eps"],host(z))
                np.testing.assert_array_equal(f["physical"],y["physical"])
                np.testing.assert_array_equal(f["output_z"],y["output_z"])
                tmp.update(y)
            tmp["draw"+str(draw)]=y["physical"]
        # Only an offline check of residual first-finger motion. Apply the SAME physical
        # zero to the remaining low-z lag entries. No change to absolute state or other sensors.
        same=c.clone()
        same[:,list(FINGER)]=0.
        diagnostic_x=controlled(same,norm,"native")
        test=integrate(flow,diagnostic_x,torch.as_tensor(f["eps"],device="cuda"),norm,track=True)
        tmp.update(x=host(x),x_native=f["x_native"],probe_x=host(diagnostic_x),
                   probe_y=test["physical"],probe_vel=test["call_velocities"],probe_ends=test["ends"],
                   ys=host(n["ys"]),ym=host(n["ym"]))
        if np.array_equal(tmp["probe_x"],tmp["x"]):
            np.testing.assert_array_equal(tmp["probe_y"],tmp["physical"])
        dump(out/f"{seed}_{t}.npz",**tmp)
        return tmp


def compare(old,new,seed,t,kind):
    mm=lambda a:float(abs(a[...,:7]).max()*1000)
    def delta(y,x):
        return y[0].astype(float)-x[8]
    orig=mm(delta(new["physical"],old["physical"]))
    i=int(abs(delta(new["physical"],old["physical"])[:7]).argmax())
    alt=mm(delta(new["probe_y"],old["probe_y"]))
    v=[mm(delta(new["draw"+str(j)],old["draw"+str(j)])) for j in range(DRAW_COUNT)]
    v2=[mm(delta(new["draw"+str(j)],old["physical"])) for j in range(DRAW_COUNT)]
    effect=mm(new["physical"][0]-new["probe_y"][0])
    states=np.stack([new["draw"+str(j)][0] for j in range(DRAW_COUNT)])
    dist=[mm((new["ends"][k,0]-old["ends"][k,8])*new["ys"]) for k in range(10)]
    first_delta=[mm((new["ends"][k,0]-new["probe_ends"][k,0])*new["ys"]) for k in range(10)]
    # A difference between two noise samples exists even at tau=0. The next statistic
    # localizes divergence only for paired, identical-noise integration.
    dv=abs(new["probe_vel"]-new["call_velocities"]).max((1,2))
    return dict(scene=seed,t=t,selected=kind,first_axis=i+1,logged_rewrite_mrad=orig,
        max_effective_abs_z=float(abs(new["x"]).max()),
        finger_abs_z=float(abs(new["x"][:,FINGER]).max()),
        max_raw_finger_z=float(abs(new["x_native"][:,FINGER]).max()),
        previous_finger_abs_z=float(abs(old["x"][:,FINGER]).max()),
        fixed_old_min_mrad=min(v2),fixed_old_max_mrad=max(v2),
        noise_both_min_mrad=min(v),noise_both_max_mrad=max(v),
        first_noise_std_max_mrad=mm(states.std(axis=0,ddof=1)),
        residual_zero_new_only_mrad=mm(delta(new["probe_y"],old["physical"])),
        residual_zero_both_mrad=alt,new_only_first_effect_mrad=effect,
        new_only_full_effect_mrad=mm(new["physical"]-new["probe_y"]),
        residual_first_velocity_change=int(np.flatnonzero(dv)[0]) if dv.any() else None,
        **{f"same_noise_new_only_delta_at_end_{k+1}_mrad":x for k,x in enumerate(first_delta)},
        **{f"overlap_different_eps_at_end_{k+1}_mrad":x for k,x in enumerate(dist)})


def run(root,src,out):
    proof=read(src/"inputs.json")
    check(proof["variant"]=="physical_zero" and proof["probe"]==sha(Path(__file__).with_name("fm_vision_probe.py")),
          "not the locked diagnostic")
    model=Policies(root)
    norm=model.models["vision"][1]
    ck=model.weights[0].tobytes().hex()
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        plans={}
        for p in src.glob(str(seed)+"_*.npz"):
            info=proof["receipts"][p.name]
            check(info["weights"]==ck and sha(p)==info["sha256"],"bad episode")
            with np.load(p) as f:
                plans[int(p.stem.split("_")[1])]=f["physical"]
        check(sorted(plans)==list(range(0,8*len(plans),8)),"temporal gap")
        rewrites={t:float(abs(plans[t][0,:7].astype(float)-plans[t-8][8,:7]).max()*1e3)
                  for t in sorted(plans) if t>=16}
        if not rewrites:
            continue
        first=next((t for t,v in rewrites.items() if v>50),None)
        worst=max(rewrites,key=rewrites.get)
        events=sorted({worst} | ({first} if first is not None else set()))
        traced={k:trace(model,norm,src,seed,k,out) for k in sorted({k for t in events for k in (t-8,t)})}
        for t in events:
            kind="first_and_max" if t==first==worst else "first" if t==first else "max"
            row=compare(traced[t-8],traced[t],seed,t,kind)
            check(abs(row["logged_rewrite_mrad"]-rewrites[t])<1e-5,"bad replay")
            rows.append(row)
            print(seed,t,kind,"rewrite",round(rewrites[t],2),"both",round(row["residual_zero_both_mrad"],2),flush=True)
    write(out/"recurrence.csv",rows)
    save(out/"complete.json",dict(inputs=sha(src/"inputs.json"),script=sha(__file__),checkpoint=ck,
           files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    with torch.inference_mode():
        run(args.root,args.source,args.out)
