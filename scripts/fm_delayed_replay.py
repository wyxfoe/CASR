"""Read-only check of the first delayed rewrite and the other four third plans using logged native noise."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from fm_vision_probe import request,physical,read,save,check,dump,sha,SEEDS
from univtac_worker import Policies


def run(root,source,out):
    model=Policies(root)
    meta=read(source/"inputs.json")
    check(meta["variant"]=="native" and meta["source"]=="lossless" and
          meta["probe"]==sha(Path(__file__).with_name("fm_vision_probe.py")),"not native packets")
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        for t in (8,16):
            p=source/f"{seed}_{t}.npz"
            proof=meta["receipts"][p.name]
            check(sha(p)==proof["sha256"] and proof["weights"]==model.weights[0].tobytes().hex(),"data changed")
            with np.load(p) as f:
                if t==8:
                    old=f["physical"][8:].astype(float)
                    continue
                packet={k:f[k] for k in ("state","rgb","touch")}
                y=physical(model.block("vision",seed,16,**packet)[None])
                np.testing.assert_array_equal(y,f["physical"])
                test=request(model,seed,16,packet,"physical_zero",track=True)
                for k in ("condition","vis","tact","eps","x_native"):
                    np.testing.assert_array_equal(f[k],test[k])
                d=test["physical"]
                dump(out/f"{seed}.npz",**test)
                rows.append(dict(scene=seed,t=16,changed=np.flatnonzero(test["x"][0]!=f["x"][0]).tolist(),
                     original_zero_error=True,original_rewrite=float(abs(y[0,:7]-old[0,:7]).max()*1000),
                     physical_zero_rewrite=float(abs(d[0,:7]-old[0,:7]).max()*1000),
                     full_arm_effect_mrad=float(abs(d[:,:7]-y[:,:7]).max()*1000),
                     first_velocity_abs_delta=float(abs(test["call_velocities"][0]-f["call_velocities"][0]).max())))
                print(rows[-1],flush=True)
    save(out/"complete.json",dict(script=sha(__file__),inputs=sha(source/"inputs.json"),rows=rows,
                                  files={p.name:sha(p) for p in out.glob("*.npz")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    with torch.inference_mode():
        run(args.root,args.source,args.out)
