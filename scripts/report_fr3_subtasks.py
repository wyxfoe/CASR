"""Audit per-window FR3 outputs, paired comparisons and branch substitutions.

The unit for replication is an episode. Cross episode draws with training seeds
and retain every window and every noise draw in a selected episode.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fr3_subtasks import TASKS, layout, read_index, sha, write
from train_fr3_subtasks import SEEDS, DRAWS, STEPS, MODES, LOOPS, protocol, cases
from openvitac_fm import scores, digest

FIELDS = ("joint","gripper")
EVENTS = {"cap":("cap_grasp","cap_release"),"draw":("dropper_grasp","bottle_arrival"),
          "dispense":("over_gauze","stand_release"),"gauze":("gauze_grasp","box_release")}


def paired(x,y,episodes):
    """Return x minus y in MSE and relative change of pooled RMSE."""
    x,y = np.broadcast_arrays(x,y)
    if x.shape!=(len(SEEDS),len(episodes)) or not np.isfinite(x+y).all():
        raise ValueError("invalid paired arrays")
    names,inv = np.unique(episodes,return_inverse=True)
    counts = np.bincount(inv)
    def aggregate(a):
        return np.stack([np.bincount(inv,weights=t) for t in a])
    ax,ay = aggregate(x),aggregate(y)
    rng = np.random.default_rng(20261217)
    ep = rng.integers(len(names),size=(2000,1,len(names)))
    seed = rng.integers(len(SEEDS),size=(2000,len(SEEDS),1))
    def values(a):
        return a[seed,ep].sum(2).mean(1)/counts[ep[:,0]].sum(1)
    a,b = values(ax),values(ay)
    pct = lambda p: np.quantile(p,[.025,.975]).tolist()
    return dict(mse_diff=float((x-y).mean()),ci95=pct(a-b),
                gain_pct=float(100*(1-np.sqrt(y.mean()/x.mean()))),
                gain_pct_ci95=pct(100*(1-np.sqrt(b/a))),
                by_seed=(x-y).mean(1).tolist(),episode_wins=int((ax.mean(0)>ay.mean(0)).sum()),
                episodes=len(names),windows=len(episodes))


def errors(pred,target):
    if pred.ndim==3:
        pred = pred[None]
    if pred.shape[1:]!=target.shape or not np.isfinite(pred).all():
        raise ValueError("invalid validation prediction")
    d = np.square(pred.astype("d")-target[None])
    return np.stack([d[...,:7].mean((0,2,3))*1e6,d[...,7].mean((0,2))],axis=-1)


def validate_record(folder,task,index):
    with np.load(folder/"validation.npz",allow_pickle=False) as f:
        ref = dict(f)
    known = set()
    for subset in ("train","val"):
        expected = [(int(n[2:]),int(t)) for n in index["split"][subset]
                    for j,t in layout(index["records"][n]) if TASKS[j]==task]
        if subset=="train":
            known = set(expected)
        else:
            np.testing.assert_array_equal(ref["ids"],np.asarray(expected))
    if any(tuple(d) not in known for d in ref["donors"]):
        raise ValueError("donors must belong to this task's training split")
    np.testing.assert_array_equal(ref["anchor"][:,None].repeat(16,axis=1),ref["hold"])
    return ref


def event_windows(index,ids,task):
    # Descriptive stratum, defined only for reporting. A predicted target must cover the anchor.
    mask = []
    for ep,t in ids:
        e = index["records"][f"ep{ep:03d}"]["events"]
        mask.append(any(t<e[k]<=t+16 for k in EVENTS[task]))
    return np.asarray(mask)


def read_run(root,folder,ref,index,task,mode,seed,steps):
    loc = folder/f"{mode}_s{seed}"
    m = json.loads((loc/"manifest.json").read_text())
    hashes = json.loads((loc/"completed.json").read_text())["sha256"]
    for f in ("manifest.json","policy.pt","metrics_dim.json","eval_val.json","val.npz","progress.jsonl"):
        if sha(loc/f)!=hashes[f]:
            raise ValueError(f"changed file {loc/f}")
    plan = protocol(root,index,task,mode,seed,steps,m["git"],sha(folder/"validation.npz"))
    if any(m[k]!=v for k,v in plan.items()):
        raise ValueError(f"protocol mismatch at {loc}")
    lines = [json.loads(t) for t in (loc/"progress.jsonl").read_text().splitlines()]
    if lines[-1]["step"]!=steps:
        raise ValueError("unfinished budget")
    records = json.loads((loc/"eval_val.json").read_text())
    arrays = {}
    with np.load(loc/"val.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(a["ids"],ref["ids"])
        if set(a.files)!=set(cases(mode))|{"ids"}:
            raise ValueError("missing intervention or unexpected array")
        for k in cases(mode):
            samples = a[k]
            if samples.shape!=(DRAWS,*ref["target"].shape):
                raise ValueError("wrong sample count")
            metric = scores(samples,ref["target"])
            np.testing.assert_allclose(metric["per_dim"],records[k]["per_dim"],rtol=1e-9,atol=1e-11)
            arrays[k] = errors(samples,ref["target"])
    return arrays,records["native"],m["device"],hashes["policy.pt"]


def task_summary(root,name,task,index,modes,steps):
    folder = root/"models"/name/task
    ref = validate_record(folder,task,index)
    ids = ref["ids"]
    events = event_windows(index,ids,task)
    arms,stats,checkpoints,swaps = {},{},{},{}
    devices = set()
    rows = []
    for mode in ("hold","hold_state","ridge",*modes):
        model = mode in modes
        if model:
            runs = [read_run(root,folder,ref,index,task,mode,s,steps) for s in SEEDS]
            checkpoints[mode] = [r[3] for r in runs]
            devices.update(r[2] for r in runs)
            per_case = {k:np.stack([r[0][k] for r in runs]) for k in cases(mode)}
            measures = [r[1] for r in runs]
            arms[mode] = per_case["native"]
            for case in cases(mode)[1:]:
                # Positive swap penalty = mismatched inputs increase MSE.
                swaps[mode+"_"+case] = {f:paired(per_case[case][:,:,j],arms[mode][:,:,j],ids[:,0])
                                         for j,f in enumerate(FIELDS)}
        else:
            arms[mode] = np.broadcast_to(errors(ref[mode],ref["target"]),(len(SEEDS),len(ids),2))
            measures = [scores(ref[mode],ref["target"])]
        stat = {field:{k:float(np.sqrt(np.mean([v[field][k]**2 for v in measures])))
                        for k in ("t1","t8","t16","chunk")} for field in FIELDS}
        native = arms[mode]
        pooled = np.sqrt(native.mean((0,1)))
        np.testing.assert_allclose(pooled,[stat["joint"]["chunk"]*1000,stat["gripper"]["chunk"]])
        stat["seed_rmse"] = np.sqrt(native.mean(1)).tolist() if model else []
        stat["events_rmse"] = np.sqrt(native[:,events].mean((0,1))).tolist()
        stats[mode] = stat
        rows.append(dict(task=task,mode=mode,windows=len(ids),episodes=len(np.unique(ids[:,0])),
                         joint_mrad=pooled[0],grip_fraction=pooled[1],t1_mrad=stat["joint"]["t1"]*1000,
                         t8_mrad=stat["joint"]["t8"]*1000,t16_mrad=stat["joint"]["t16"]*1000,
                         event_windows=int(events.sum()),event_mrad=stat["events_rmse"][0],
                         event_grip=stat["events_rmse"][1]))
    if len(devices)!=1:
        raise ValueError(f"require matched hardware within a task, got {devices}")
    pairs = [(a,b) for b in modes for a in ("hold","hold_state","ridge","state","vision","touch","parallel","query","loop_fixed")
             if a in arms and a!=b]
    diffs = {}
    for a,b in pairs:
        diffs[a+"_minus_"+b] = {f:paired(arms[a][:,:,j],arms[b][:,:,j],ids[:,0]) for j,f in enumerate(FIELDS)}
    return rows, dict(stats=stats,contrasts=diffs,swap_minus_native=swaps,device=next(iter(devices)),
                      checkpoints=checkpoints,windows=len(ids),episodes=len(np.unique(ids[:,0])),
                      donors=digest(ref["donors"].tolist()),event_windows=int(events.sum()),
                      event_anchors=EVENTS[task])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--name",required=True)
    parser.add_argument("--modes",nargs="+",choices=MODES+LOOPS,default=MODES)
    parser.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    parser.add_argument("--steps",default=STEPS,type=int)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    index = read_index(a.root)
    results,rows = {},[]
    for task in a.tasks:
        records,results[task] = task_summary(a.root,a.name,task,index,a.modes,a.steps)
        rows.extend(records)
        for r in records:
            print(task,r["mode"],round(r["joint_mrad"],3),round(r["grip_fraction"],5),flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"results.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write(a.out/"summary.json",dict(tasks=results,steps=a.steps,seeds=SEEDS,draws=DRAWS,
        index=sha(a.root/"index.json"),feature_bank=sha(a.root/"features/complete.json"),
        units="joint mrad^2 and gripper fraction^2 for paired differences, native joint RMSE in rad except seed/event values in mrad",
        bootstrap="episode x train seed, 2000 paired replicates; descriptive, no multiplicity correction"))
    print("COMPLETE",a.out,flush=True)


if __name__=="__main__":
    main()
