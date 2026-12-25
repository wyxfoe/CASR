"""Trace real UniVTAC control blocks back to their archived normalization and native states.

Read-only inputs. No model invocations, alternative commands or scene changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from casr_movie import read, sha, require, write
from index_casr_diagnosis import write_rows
from openvitac_fm import condition, statistics, LAGS
from openvitac_policy import sim_state
from report_univtac import ROOT, MAIN, MODES, SEEDS, TASK, EXEC
from univtac_data import aligned, protocol
from train_openvitac_native import native_windows


def standardizer():
    spec=protocol(ROOT)
    cache=ROOT/"unidev01/cache"/TASK
    seal=read(cache/"complete.json")
    require(seal["spec"]==spec and len(spec["train"])==16 and LAGS==(1,4,8),"wrong dataset")
    all_c,all_y,changes=[],[],[]
    for key in spec["train"]:
        r=spec["files"][key]
        path=ROOT/"data"/r["file"]
        require(sha(path)==r["sha256"] and sha(cache/(key+".npz"))==seal["files"][key+".npz"],
                "changed source")
        with h5py.File(path,"r") as raw:
            q=raw["embodiment/joint"][:,:8].astype("f")
        changes.append(np.diff(q,axis=0))
        c,y=native_windows(*aligned(q))
        with np.load(cache/(key+".npz")) as f:
            np.testing.assert_array_equal(c,f["cond"])
            np.testing.assert_array_equal(y,f["target"])
        all_c.append(c)
        all_y.append(y)
    c=np.concatenate(all_c)
    y=np.concatenate(all_y)
    require(len(c)==515 and c.shape[1]==32 and y.shape==(515,16,8),"training coverage")
    stats=statistics(c,y)
    weights={}
    for mode in MODES:
        d=ROOT/"unidev01/policy"/TASK/(mode+"_s0")
        p=d/"policy.pt"
        weights[mode]=sha(p)
        require(weights[mode]==read(d/"completed.json")["sha256"][p.name],"changed checkpoint")
        ck=torch.load(p,weights_only=True,map_location="cpu")
        for k,z in stats.items():
            np.testing.assert_array_equal(ck["norm"][k].numpy(),z)
    z=(c-stats["cm"])/stats["cs"]
    ref=dict(training_episodes=len(all_c),training_windows=len(c),checkpoints=weights,
             observation_lags=LAGS,condition_means=stats["cm"],condition_scales=stats["cs"],
             absolute_training_peak_z=float(abs(z).max()),per_coordinate_peak_z=abs(z).max(0),
             finger_lag_scales_um=40000.*stats["cs"][[15,23,31]],
             max_train_step_rad=float(abs(np.concatenate(changes)[:,:7]).max()))
    return ref


def measures(q,cmd,refs,fm):
    # q[t] is measured before issuing cmd[t]. Tracking uses the boundary after that action.
    n=len(cmd)
    require(len(q)==n+1 and q.shape[1]==9 and cmd.shape[1]==8 and np.isfinite(q).all()
            and np.isfinite(cmd).all(),"unaligned episode")
    rows=[]
    for i in range(0,n,EXEC):
        top=min(n,i+EXEC)
        u=cmd[i:top]
        follow=q[i+1:top+1,:7]-u[:,:7]
        delta=cmd[i,:7]-q[i,:7]
        jumps=float(abs(delta).max())
        prev=cmd[i-1] if i else q[0,:8]
        row=dict(step=i+1,start_s=i/60,steps=top-i,
                 first_target_vs_measured_max_rad=jumps,largest_change_joint=int(np.argmax(abs(delta)))+1,
                 first_target_vs_previous_target_max_rad=float(abs(u[0,:7]-prev[:7]).max()),
                 block_arm_tracking_mae_mrad=float(1000*np.mean(abs(follow))),
                 block_finger_tracking_mae_um=float(1e6*np.mean(abs(q[i+1:top+1,7]-u[:,7]))),
                 exceeds_largest_demonstration_increment=bool(jumps>refs["max_train_step_rad"]))
        if fm:
            hist=np.stack([sim_state(q[j,:8]) for j in np.maximum(np.arange(i-8,i+1),0)])
            c=condition(hist)
            z=(c-refs["condition_means"])/refs["condition_scales"]
            row.update(max_abs_current_z=float(abs(z[:8]).max()),
                       max_abs_arm_lag_z=float(abs(z[8:].reshape(3,8)[:,:7]).max()),
                       max_abs_finger_lag_z=float(abs(z[[15,23,31]]).max()),
                       outside_training_z=bool(abs(z).max()>refs["absolute_training_peak_z"]))
            for k,pos in zip(LAGS,[15,23,31]):
                row[f"finger_change_{k}_um"]=float(1e6*(q[i,7]-q[max(0,i-k),7]))
                row[f"finger_change_{k}_z"]=float(z[pos])
        rows.append(row)
    return rows


def inspect(run,refs):
    root=ROOT/"output"/run
    proof=read(root/"complete.json")
    plan=read(root/"plan.json")
    require(sha(root/"plan.json")==proof["plan"] and set(plan["seeds"])==set(SEEDS) and
            plan["prefix"]==EXEC and plan["decimation"]==2 and plan["clock"]==60,"invalid rollout")
    rows=[]
    episodes=[]
    for seed,mode in plan["cases"]:
        key=f"{seed}_{mode}"
        d=root/key
        r=read(d/"result.json")
        fm=mode in MODES
        require(proof["results"][key]==r and (not fm or r["checkpoint"]==refs["checkpoints"][mode])
                and r["files"]["trajectory.npz"]==sha(d/"trajectory.npz"),"wrong model or trace")
        with np.load(d/"trajectory.npz") as z:
            q=z["q"]
            u=z["target"]
            start=int(mode=="diffusion")
            np.testing.assert_array_equal(z["predicted"][:,start:start+EXEC].reshape(-1,8)[:len(u)],u)
            np.testing.assert_array_equal(np.diff(z["physical"]),np.full(len(u),2))
            metrics=measures(q,u,refs,fm)
        require(r["replans"]==len(metrics) and r["steps"]==len(u),"missing requests")
        common=dict(scene=seed,policy=mode,success=r["success"],source=str(d/"trajectory.npz"),
                    trace=r["files"]["trajectory.npz"])
        rows.extend({**common,**v} for v in metrics)
        second=metrics[1] if len(metrics)>1 else {}
        episodes.append(dict(**common,first_block_mae_mrad=metrics[0]["block_arm_tracking_mae_mrad"],
              first_jump_rad=metrics[0]["first_target_vs_measured_max_rad"],
              second_jump_rad=second.get("first_target_vs_measured_max_rad"),
              second_jump_vs_previous_target_rad=second.get("first_target_vs_previous_target_max_rad"),
              second_finger_lag_z=second.get("max_abs_finger_lag_z"),
              second_arm_lag_z=second.get("max_abs_arm_lag_z"),second_current_z=second.get("max_abs_current_z"),
              first_z_exceedance_s=next((v["start_s"] for v in metrics if v.get("outside_training_z")),None),
              all_steps_mae_mrad=float(np.mean(abs(q[1:,:7]-u[:,:7]))*1000)))
    return rows,episodes


def summarize(items):
    entries={}
    for m in sorted({r["policy"] for r in items}):
        x=[r for r in items if r["policy"]==m]
        require(sorted(v["scene"] for v in x)==list(SEEDS),"unmatched trials")
        group=dict(successes=sum(v["success"] for v in x),n=len(x))
        for key in ("first_block_mae_mrad","first_jump_rad","second_jump_rad","second_finger_lag_z",
                    "second_arm_lag_z","second_current_z","second_jump_vs_previous_target_rad","all_steps_mae_mrad"):
            vals=[v[key] for v in x if v[key] is not None]
            if vals:
                group[key]=dict(n=len(vals),low=min(vals),median=float(np.median(vals)),high=max(vals))
        entries[m]=group
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--out",type=Path,default=MAIN/"univtac_grasp_classify/tracking")
    a=p.parse_args()
    refs=standardizer()
    blocks,items=[],[]
    for run in a.runs:
        b,e=inspect(run,refs)
        blocks.extend(b)
        items.extend(e)
    groups=summarize(items)
    a.out.mkdir(exist_ok=True,parents=True)
    write_rows(a.out/"replans.csv",blocks)
    write_rows(a.out/"tracking.csv",items)
    write(a.out/"summary.json",dict(stats=refs,by_policy=groups,
          definition="All 16 training episodes, no additional predictions. Current q and lagged changes use "
          "the original FM checkpoint normalization. Target-minus-current is distinct from tracking error. "
          "Control logs establish order but cannot identify which input caused an action."))
    print("Verified",len(items),"rollouts",len(blocks),"replans")
    for m,r in groups.items():
        print(m, "first MAE",r["first_block_mae_mrad"],"second max jump",r.get("second_jump_rad"),
              "second finger lag",r.get("second_finger_lag_z"))


if __name__=="__main__":
    main()
