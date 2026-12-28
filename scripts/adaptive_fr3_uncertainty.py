"""Trajectory × seed sensitivity alongside the frozen fixed-seed FR3 contrasts.

Each draw is applied to both arms. The official point estimate continues to
pool all individual squared errors, including out-of-range gripper predictions.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from adaptive_plan import FR3, TASKS, emit, read, require, sha, tabulate


def weighted(trials, scale):
    return scale*np.sqrt(trials[...,0]/trials[...,1])


def compare(task, rows, replicates=10_000):
    rows = [r for r in rows if r["task"]==task]
    names=sorted({int(r["episode"]) for r in rows})
    n=len(names)
    cells={(r["mode"],int(r["seed"]),int(r["episode"])):r for r in rows}
    require(n and len(cells)==len(rows)==len(TASKS[task])*3*n,"unpaired trajectories")
    rng=np.random.default_rng(20261229)
    ids=rng.integers(n,size=(replicates,n))
    seeds=rng.integers(3,size=(replicates,3))
    # All observations for sampled (seed, episode) stay together, including
    # overlapping horizons and the four model draws for each decision.
    out=[]
    for metric,sse,count,scale in (("joint_rmse_mrad","joint_sse_rad2","joint_n",1000.),
                                    ("gripper_rmse","gripper_sse","gripper_n",1.)):
        def matrix(m):
            return np.array([[[float(cells[m,j,e][k]) for k in (sse,count)]
                               for e in names] for j in range(3)])
        def compute(a):
            point=a.sum(axis=(0,1))
            reps=a[seeds[:,:,None],ids[:,None,:]].sum(axis=(1,2))
            return [weighted(v,scale) for v in (
                point, reps, a.sum(1),a.sum(0),point[None]-a.sum(0))]
        ref=matrix("Full")
        aa=compute(ref)
        for m in ("V","D","IS"):
            other=matrix(m)
            require(np.array_equal(ref[...,1],other[...,1]),"unequal denominators")
            delta,dist,s,d,loo=[a-b for a,b in zip(aa,compute(other))]
            lo,hi=np.quantile(dist,[.025,.975])
            out.append(dict(task=task,contrast="Full-"+m,metric=metric,demos=n,delta=delta,
                ci95_low=lo,ci95_high=hi,repetitions=replicates,bootstrap_seed=20261229,
                seed0=s[0],seed1=s[1],seed2=s[2],lower_in_seeds=int((s<0).sum()),
                mean_demo_delta=d.mean(),min_loo_delta=loo.min(),max_loo_delta=loo.max(),
                signs_flipped=int((delta*loo<0).sum())))
    return out


def bounds(root):
    for task in FR3:
        for mode in TASKS[task]:
            for seed in range(3):
                folder=root/"train"/task/f"{mode}_s{seed}"
                done=read(folder/"completed.json")
                path=folder/"predictions.npz"
                require(sha(path)==done["sha256"]["predictions.npz"],"validation digest")
                with np.load(path,allow_pickle=False) as data:
                    a=data["pred"][...,7]
                    target=data["target"][...,7]
                    require(np.isfinite(a).all() and np.max(target)<=1 and np.min(target)>=0,
                            "unrecognized gripper scale")
                    yield dict(task=task,mode=mode,seed=seed,predictions=a.size,below_zero=int((a<0).sum()),
                               above_one=int((a>1).sum()),min=float(a.min()),max=float(a.max()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    with (opt.audit/"fr3_demo.csv").open() as f:
        demos=list(csv.DictReader(f))
    with (opt.audit/"fr3_paired.csv").open() as f:
        paired={(r['task'],r['contrast'],r['metric']):float(r['delta']) for r in csv.DictReader(f)}
    extra=[r for t in FR3 for r in compare(t,demos)]
    require(len(extra)==len(paired) and all(abs(r["delta"]-paired[r["task"],r["contrast"],r["metric"]])
                                         < 1.e-10 for r in extra), "point estimate differs")
    gripper=list(bounds(opt.run))
    opt.out.mkdir(exist_ok=False,parents=True)
    emit(opt.out/"fr3_crossed_intervals.csv",tabulate(extra))
    emit(opt.out/"fr3_gripper_range.csv",tabulate(gripper))


if __name__=="__main__":
    main()
