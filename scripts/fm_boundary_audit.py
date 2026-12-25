"""Forensic control reconstruction from sealed development data. Never opens a held-out episode.

Examples and field units in docs/results/fm_boundary/README.md. All command indices are zero-based.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import torch
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    import os
    zstd = Path(__file__).resolve().parents[1]/"runs/bench_dev_20261221/deps/hdf5plugin/plugins"
    if (zstd/"libh5zstd.so").exists():
        os.environ.setdefault("HDF5_PLUGIN_PATH", str(zstd))

TOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOP))
from openvitac_fm import condition, statistics
from openvitac_policy import sim_state, sim_targets
from train_openvitac_native import native_windows
from tacmind_features import windows
from univtac_data import protocol, aligned, REV
from report_univtac import assess

U = Path("runs/univtac_20261223")
T = Path("runs/bench_dev_20261221")
O = Path("runs/openvitac_20261215/native01")
R = Path("runs/casr_main_experiments")
V = Path("runs/isaac_visual_diagnosis")
TASK = "grasp_classify"
FM = ("vision", "parallel", "query", "hybrid")
LAGS = (0, 1, 4, 8)
BASE = "20d1dd34bde11e863c7bb6664a0c31a4c82de0c5"


def read(p):
    return Path(p).read_text()


def js(p):
    return json.loads(read(p))


def validate(ok, msg):
    if not ok:
        raise ValueError(msg)


def checksum(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(p, content):
    with p.open("x") as f:
        json.dump(content, f, ensure_ascii=False, allow_nan=False, indent=2,
                  default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        f.write("\n")


def table(p, rows):
    validate(len(rows) > 0, "empty table "+str(p))
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def git(*args):
    return subprocess.check_output(["git", *map(str,args)], text=True).strip()


def physical_condition(q, tm):
    """Only state inputs are scaled. Subtract in the same float32 order as the worker."""
    states = np.asarray(q, dtype=np.float32)
    if not tm:
        states = np.stack([sim_state(row[:8]) for row in states])
    validate(states.shape[1] == (9 if tm else 8), "wrong observation width")
    t = np.arange(len(states))
    c = np.concatenate([states]+[states-states[np.maximum(t-k, 0)] for k in LAGS[1:]], 1)
    np.testing.assert_array_equal(c, condition(states[np.maximum(0, t[:, None]+np.arange(-8, 1))]))
    return c


def original(task):
    """Training episodes in original concatenation order. No directory-wide HDF5 enumeration."""
    if task == TASK:
        spec = protocol(U)
        meta = js(U/"unidev01/cache"/task/"complete.json")
        validate(len(spec["train"]) == 16 and meta["spec"] == spec and meta["official"] == REV, "bad input")
        for k in spec["train"]:
            rec = spec["files"][k]
            path = U/"data"/rec["file"]
            validate(checksum(path)==rec["sha256"], "training hash")
            with h5py.File(path) as f:
                q = f["embodiment/joint"][:,:8].astype("f")
                np.testing.assert_array_equal(np.diff(f["step"][:]),2)
            c, y = native_windows(*aligned(q))
            cache = U/"unidev01/cache"/task/(k+".npz")
            validate(checksum(cache)==meta["files"][cache.name], "cache hash")
            with np.load(cache) as z:
                np.testing.assert_array_equal(c,z["cond"])
                np.testing.assert_array_equal(y,z["target"])
            yield k, q, q[1:], c, y, path, rec["sha256"]
    elif "/" in task:
        base = T/"hdf5"/task
        split = js(base/"verified.json")["split"]
        stamp = js(T/"cache_v1"/task/"complete.json")
        entries = {f"{task}/{r['seed']}": r for r in js(base/"collection.json")["episodes"]}
        validate(stamp["names"][:stamp["ntrain"]] == split["train"] and len(split["train"]) == 80,
                 "training order")
        for k in split["train"]:
            row = entries[k]
            path = base/row["file"]
            validate(checksum(path)==row["sha256"], "bad training HDF5 "+k)
            with h5py.File(path) as f:
                m = json.loads(f["data"].attrs["env_args"])
                joint = m["joint_action"]
                validate(joint["state_names"][:7] == joint["arm_joint_names"] and
                         joint["observations"]=="pre-action" and abs(m["control_dt"]-.05)<1e-8, "TacMind axes")
                q = f["data/demo_0/obs/joint_pos"][:].astype("f")
                y = f["data/demo_0/actions"][:].astype("f")
                y[:,:7] = y[:,:7]*np.asarray(joint["arm_scale"],"f")+np.asarray(joint["arm_offset"],"f")
            c,b = windows(q,y)
            yield k,q,y,c,b,path,row["sha256"]
    else:
        spec = js(O/task/"manifest.json")
        ledger = js(O/task/"complete.json")
        validate(len(spec["split"]["train"])==16, "native split")
        for k in spec["split"]["train"]:
            path = O/task/(k+".npz")
            validate(checksum(path)==ledger[k]["sha256"], "native source changed")
            with np.load(path) as z:
                q,y = z["state"],z["target"]
                np.testing.assert_array_equal(z["commands"][z["ticks"][:,1]-1], y)
                np.testing.assert_array_equal(q[1:], z["post"][:-1])
            c,b = native_windows(q,y)
            yield k,q,y,c,b,path,ledger[k]["sha256"]


def training(task, inventory):
    cc,yy,step,lag,origin = [],[],[],[],[]
    tm = "/" in task
    for name, q, y, c, b, path, h in original(task):
        count = len(y)-15
        np.testing.assert_array_equal(c,physical_condition(q[:count],tm))
        label = y.copy()
        if not tm:
            label[:,7] /= .04
        np.testing.assert_array_equal(b, label[np.arange(count)[:,None]+np.arange(16)])
        cc.append(c)
        yy.append(b)
        step.append(np.diff(y[:,:7].astype(float),axis=0))
        # Match the controller boundary only as a reference. A measured label at t+1 is not a sent command.
        if task != TASK:
            lag.append(q[1:,:7].astype(float)-y[:-1,:7])
        origin.append(dict(task=task,episode=name,file=str(path),sha256=h,windows=count))
    c,y = np.concatenate(cc),np.concatenate(yy).reshape(-1,8)
    a = {}
    for key,x in (("c", c),("y",y)):
        a[key+"m"] = x.mean(0,dtype="d").astype("f")
        a[key+"std"] = x.std(0,dtype="d")
        a[key+"s"] = np.maximum(1e-5,a[key+"std"]).astype("f")
    for key,x in statistics(c,y).items():
        np.testing.assert_array_equal(a[key],x)
    models = [m for m in inventory["models"] if m["task"]==task and m["mode"] in FM and m["seed"]==0]
    validate(len(models)==4, "missing weights")
    ckpts = {}
    for m in models:
        folder = Path(m["path"])
        p = folder/"policy.pt"
        validate(checksum(p)==m["checkpoint"] and js(folder/"manifest.json")["train"]==len(c), "weight provenance")
        state = torch.load(p, map_location="cpu", weights_only=True)
        norm = state["normalization" if tm else "norm"]
        for key in ("cm","cs","ym","ys"):
            np.testing.assert_array_equal(a[key],norm[key].numpy(),err_msg=task+" "+key)
        ckpts[m["mode"]] = m["checkpoint"]
    z = (c-a["cm"])/a["cs"]
    dz = np.abs(np.concatenate(step))
    a.update(task=task, tm=tm, windows=len(c), training_episodes=len(origin), weights=ckpts,
             peak=np.max(abs(z),axis=0),peak_all=float(np.max(abs(z))),
             c_min=c.min(0), c_max=c.max(0), y_min=y.min(0), y_max=y.max(0),
             train_max_step=float(dz.max()),train_p99_step=np.percentile(dz.max(1),99),
             train_max_per_joint=dz.max(0), max_label_vs_next_state_rad=float(abs(np.concatenate(lag)).max()) if lag else None)
    if task==TASK:
        validate(len(c)==515, "unexpected training set")
    print("Checked",task,len(c),"windows",len(models),"checkpoints","train max z",a["peak_all"],
          "step mrad",a["train_max_step"]*1000, flush=True)
    return a, origin


def norm_rows(a):
    rows = []
    for key in ("c","y"):
        d = 9 if a["tm"] and key=="c" else 8
        for j, val in enumerate(a[key+"m"]):
            i = j%d
            factor = 1 if i<7 or a["tm"] else .04
            unit = "rad" if i<7 else "command[-1,1]" if a["tm"] and key=="y" else "m"
            rows.append(dict(task=a["task"],kind=key,index=j,axis=i+1,lag=LAGS[j//d] if key=="c" else None,
                 physical_unit=unit,physical_per_model_unit=factor,mean=float(val),std=a[key+"std"][j],
                 denominator=float(a[key+"s"][j]),floor_active=bool(a[key+"std"][j]<1e-5),
                 mean_physical=float(val)*factor,std_physical=a[key+"std"][j]*factor,
                 denominator_physical=float(a[key+"s"][j])*factor,
                 min_physical=float(a[key+"_min"][j])*factor,max_physical=float(a[key+"_max"][j])*factor,
                 train_peak_abs_z=float(a["peak"][j]) if key=="c" else None))
    return rows


def fit(out, inventory):
    out.mkdir(exist_ok=False,parents=True)
    inputs, refs, channels = [],{},[]
    for t in (TASK,"weight_classification","recog/07","hardness_classification","recog/03","precision/04","dynamic/00"):
        a, orig = training(t,inventory)
        refs[t] = a
        channels.extend(norm_rows(a))
        inputs.extend(orig)
    table(out/"training_sources.csv",inputs)
    table(out/"normalization.csv",channels)
    save_json(out/"training.json",refs)
    return refs


@dataclass
class Trace:
    task: str
    mode: str
    seed: int
    group: str
    success: bool
    path: Path
    q: np.ndarray                  # measured at command boundary, rad and m
    plans: np.ndarray | None       # offset removed, arm rad, finger m before downstream saturation
    sent: np.ndarray               # logged outgoing target, rad and m
    processed: np.ndarray | None   # controller target, when observed
    hz: int
    prefix: int
    initial_offset: int = 0
    finger_target_raw: np.ndarray | None = None
    ticks: np.ndarray | None = None
    contact: np.ndarray | None = None
    item: np.ndarray | None = None
    ee: np.ndarray | None = None
    score: dict | None = None

    def key(self):
        return dict(group=self.group,task=self.task,policy=self.mode,scene=self.seed,
                    success=int(self.success),prefix=self.prefix,hz=self.hz)

    def check(self):
        n=len(self.sent)
        validate(self.sent.shape==(n,8) and len(self.q)==n+1 and self.q.shape[1] in (8,9)
                 and np.isfinite(self.q).all() and np.isfinite(self.sent).all(), "bad boundaries")
        if self.plans is not None:
            validate(self.plans.shape[0]==(n+self.prefix-1)//self.prefix and
                     self.plans.shape[2]==8 and np.isfinite(self.plans).all(),"bad blocks")
        return self


def align(p, mode, tm=False):
    # DP's index 0 covers the prior action. Native TacMind DP exposes just its aligned prefix.
    first=int(mode=="diffusion" and not tm)
    return p[:,first:].copy(),first


def univtac(folder, group, model_hash=None):
    r=js(folder/"result.json")
    p=folder/"trajectory.npz"
    validate(all(checksum(folder/k)==v for k,v in r["files"].items()) and r["task"]==TASK
             and not r["force"] and r["train_seed"]==0 and r["clock_hz"]==60 and r["max_steps"]==300,
             f"unverified {folder}")
    if model_hash is not None:
        validate(r["checkpoint"]==model_hash,"different policy")
    with np.load(p) as z:
        n=r["steps"]
        q,y,u=z["q"],z["predicted"],z["target"]
        validate(y.shape==(r["replans"],16,8) and n==len(u),"unmatched block count")
        np.testing.assert_array_equal(np.diff(z["physical"]),2)
        np.testing.assert_array_equal(z["time"],np.arange(n+1)/60)
        b,off=align(y,r["policy"])
        np.testing.assert_array_equal(b[:,:8].reshape(-1,8)[:n],u)
        item,ee=z["item"],z["ee"]
        other="orange" if r["goal"]=="green" else "green"
        check,detail,dist=assess(item,z[r["goal"]][0],z[other][0])
        np.testing.assert_array_equal(check,z["success"])
        validate(bool(check[-1])==r["success"] and not check[:-1].any(),"terminal gate")
        # New evidence may include pre-physics Isaac position targets. Older runs do not.
        proc=z["adopted"] if "adopted" in z else None
        if proc is not None:
            validate(proc.shape==(n,9),"controller width")
            np.testing.assert_array_equal(proc[:,:8],u)
            np.testing.assert_array_equal(proc[:,8],u[:,7])
        return Trace(TASK,r["policy"],r["scene"],group,r["success"],p,q,b,u,proc,60,8,off,u[:,7],
                     item=item,ee=ee,score={**detail,"end_gap_mm":float(dist[-1]*1000),
                     "choice":r["choice"],"goal":r["goal"],"reason":r["reason"]}).check()


def native(e):
    path=Path(e["source"])
    p=path.with_suffix(".npz")
    r=js(path)
    validate(r["sha256"]==checksum(p) and js(p.parent/"complete.json")[p.stem]==r
             and r["success"]==e["success"], "incomplete native log")
    with np.load(p) as z:
        obs,u,actual=z["observed"],z["requested"],z["actual"]
        blocks,off=align(z["blocks"],e["policy"])
        n=len(u)
        validate(len(actual) in (2*n,2*n-1) and len(obs)==len(actual)+1,"native tick coverage")
        # A native episode can terminate after the first of the last two physics ticks.
        ticks=np.minimum(2*np.arange(n+1),len(actual))
        q=obs[ticks]
        np.testing.assert_array_equal(q[:-1],obs[:2*n:2])
        np.testing.assert_array_equal(actual,np.repeat(u,2,axis=0)[:len(actual)])
        original=blocks[:,:8].reshape(-1,8)[:n]
        np.testing.assert_array_equal(sim_targets(original),u)
        raw=original[:,7].copy()
        blocks[:,:,7]*=.04
        return Trace(e["task"],e["policy"],e["scene_seed"],"nominal",r["success"],p,q,blocks,u,
                     actual[ticks[1:]-1],60,8,off,raw,ticks=ticks).check()


def tacmind(folder, group):
    m=js(folder/"metrics.json")
    source=Path(m["source"])
    trace=js(source/"trace.json")
    p=folder/"trajectory.npz"
    validate(checksum(p)==m["trajectory_sha256"] and checksum(source/"trace.json")==m["trace_sha256"]
             and all(checksum(source/k)==h for k,h in trace["files"].items()),"unverified sensor stream")
    cfg=trace["contract"]
    j,g=cfg["joint_action"],cfg["gripper_action"]
    validate(j["arm_joint_names"]==trace["joint_names"][:7] and len(g["open"])==2, "joint order")
    opened,closed=np.asarray(g["open"]),np.asarray(g["closed"])
    with np.load(p) as z:
        q,ap,raw=z["joints"],z["applied_targets"],z["raw_targets"]
        command=z["controller_command"]
        np.testing.assert_allclose(command[:,:7]*j["arm_scale"]+j["arm_offset"],z["arm_processed"],rtol=0,atol=3e-6)
        np.testing.assert_allclose(z["arm_processed"],ap[:,:7],rtol=0,atol=3e-6)
        np.testing.assert_allclose(np.clip(raw[:,7],-1,1),ap[:,7],rtol=0,atol=1e-6)
        physical=lambda x:closed+(opened-closed)*((x[...,None]+1.)*.5)
        np.testing.assert_allclose(physical(ap[:,7]),z["finger_processed"],rtol=0,atol=3e-6)
        proc=np.column_stack((z["arm_processed"],z["finger_processed"]))
        sent=np.column_stack((ap[:,:7],physical(ap[:,7])[:,0]))
        plans=None
        if "predicted_chunks" in z:
            b,off=align(z["predicted_chunks"],m["mode"],True)
            np.testing.assert_array_equal(b[:,:4].reshape(-1,8)[:len(raw)],raw)
            plans=b.astype(float)
            plans[:,:,7]=physical(b[:,:,7])[...,0]
        validate(m["success"]==bool(z["success"].any()),"terminal receipt")
        return Trace(m["task"],m["mode"],m["scene_seed"],group,m["success"],p,q,plans,sent,
                     proc,20,4,0,raw[:,7],contact=z["gel_peak_N"].reshape(len(q),-1).max(1)).check()


def traces(inventory):
    lookup={(m["task"],m["mode"]):m["checkpoint"] for m in inventory["models"] if m["seed"]==0}
    archive=js(R/"reports/failure_analysis.json")
    for e in archive["episodes"]:
        task,mode,seed=e["task"],e["policy"],e["scene_seed"]
        if task==TASK:
            folder=Path(e["source"]).parent
            plan=js(folder.parent/"plan.json")
            proof=js(folder.parent/"complete.json")
            validate(proof["plan"]==checksum(folder.parent/"plan.json") and plan["upstream"]==REV
                     and plan["prefix_start"][mode]==int(mode=="diffusion") and
                     proof["results"][folder.name]==js(folder/"result.json"),"different cohort")
            yield univtac(folder,"nominal",lookup[task,mode])
        elif e["benchmark"]=="OpenViTac":
            validate(js(e["source"])["weights"]==lookup[task,mode],"unexpected native model")
            yield native(e)
        elif e["evidence"]=="trajectory":
            d=V/task.replace("/","_")/f"seed_{seed}"/mode
            validate(js(d/"metrics.json")["run"] in Path(e["source"]).parts,"replaced historical trajectory")
            yield tacmind(d,"nominal")
    for e in archive["repeats"]:
        d=V/e["task"].replace("/","_")/f"seed_{e['scene_seed']}"/e["policy"]
        yield tacmind(d,e["record_type"])


def replay_reference():
    rows=[]
    for seed in (13,83):
        files=list((U/"output/replay02").rglob(f"{seed}.json"))
        validate(len(files)==1,"missing validation replay")
        path=files[0]
        x=js(path)
        rec=js(path.with_name(f"{seed}_qpos_summary.json"))
        validate(rec["success_during_trajectory"] and rec["terminal_eval_success"],"expert score")
        sent=np.asarray([s["applied_action"] for s in x])
        after=np.asarray([s["real_qpos"] for s in x])
        np.testing.assert_array_equal(sent,np.asarray([s["target_qpos"] for s in x])[:,:8])
        for i,(s,q) in enumerate(zip(sent,after)):
            rows.append(dict(seed=seed,t=i,arm_post_mae_mrad=abs(q[:7]-s[:7]).mean()*1000,
                max_cmd_increment_mrad=abs(s[:7]-sent[i-1,:7]).max()*1000 if i else None,
                first_finger_target_um=s[7]*1e6,first_finger_post_um=q[7]*1e6,
                finger_lag1_um=(q[7]-after[i-1,7])*1e6 if i else None,post_error_um=(q[7]-s[7])*1e6,
                source=str(path),sha256=checksum(path)))
    return rows


def diffs(prev, old, new, sent, pre, post):
    """Signed, same joint at the same time. Only then take norms."""
    prev,old,new,sent,pre,post=(np.asarray(x,dtype="d") for x in (prev,old,new,sent,pre,post))
    vectors=dict(prev_minus_pre=prev-pre, old_minus_prev=old-prev, new_minus_old=new-old,
                 sent_minus_new=sent-new, sent_minus_pre=sent-pre, sent_minus_prev=sent-prev,
                 post_minus_sent=post-sent, post_minus_pre=post-pre)
    total=sum(list(vectors.values())[:4])
    np.testing.assert_allclose(total,sent-pre,atol=1e-12,rtol=0)
    return vectors


def overlap(blocks, k, stride):
    width=blocks.shape[1]-stride
    validate(width>0 and 0<k<len(blocks),"overlap unavailable")
    return blocks[k-1,stride:],blocks[k,:width]


def first(mask):
    z=np.flatnonzero(mask)
    return int(z[0]) if len(z) else None


def summary(x):
    x=np.abs(np.asarray(x,dtype="d"))
    return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))


def breakdown(trace, ref, out):
    s=trace
    key=s.key()
    q,u=s.q.astype(float),s.sent.astype(float)
    p=s.plans.astype(float) if s.plans is not None else None
    n,b=len(u),s.prefix
    d=9 if ref["tm"] else 8
    tm=ref["tm"]
    calls=np.arange(0,n,b)
    phys=physical_condition(q,tm)
    z=(phys-np.asarray(ref["cm"],"f"))/np.asarray(ref["cs"],"f")
    validate(z.shape==(n+1,4*d),"condition width")
    # At non-request ticks this is a post-hoc projection, never a model input.
    slots=np.array([d*j+i for j in (1,2,3) for i in range(7,d)])
    arm=np.array([d*j+i for j in (1,2,3) for i in range(7)])
    peak=np.asarray(ref["peak"])
    gap=abs(z)>peak+1e-5
    extreme=abs(z)>ref["peak_all"]+1e-5
    commanded=s.processed.astype(float) if s.processed is not None else u
    delta=u[:,:7]-q[:-1,:7]
    post=q[1:,:7]-u[:,:7]
    trk=np.mean(abs(post),1)*1000
    pre_max=abs(delta).max(1)*1000
    jumps=np.r_[np.nan,abs(np.diff(u[:,:7],axis=0)).max(1)*1000]
    mask=np.arange(n)%b==0
    mask[0]=False
    bound=ref["train_max_step"]*1000
    other=np.nonzero(~mask)[0][1:]
    def peakz(j,ix):
        return float(abs(z[j,ix]).max())
    def run_of_recovery(fault):
        # First complete execution interval with neither a >50 mrad jump nor >5 mrad post MAE.
        if fault is None:
            return None
        for j in range(fault+1,n-b+1):
            if (jumps[j:j+b]<=50).all() and (trk[j:j+b]<=5).all():
                return j
    def crossing(a):
        j=first(a)
        return int(calls[j]) if j is not None else None
    has_tail=p is not None and p.shape[1]>b
    row={**key,"steps":n,"requests":len(calls) if p is not None else None,
         "has_overlap":has_tail,"prefix_start":s.initial_offset if p is not None else None,
         "controller_observed":s.processed is not None, "condition_role":"worker" if s.mode in FM else "projected",
         "source":str(s.path),"hash":checksum(s.path),"train_max_abs_z":ref["peak_all"],
         "train_peak_increment_mrad":bound,
         "first_pre_max_mrad":pre_max[0],
         "first_block_mae_mrad":trk[:b].mean(),"second_block_mae_mrad":trk[b:2*b].mean() if n>b else None,
         "third_block_mae_mrad":trk[2*b:3*b].mean() if n>2*b else None,"all_mae_mrad":trk.mean(),
         "worst_joint_mae_mrad":abs(post).mean(0).max()*1000,"worst_joint_mae_axis":int(abs(post).mean(0).argmax()+1),
         "peak_post_step_mae_mrad":trk.max(),"first_mae_gt5_t":first(trk>5),
         "first_jump_gt50_t":first(jumps>50),"first_jump_gt_train_t":first(jumps>bound),
         "first_observed_finger_lag_gt_train_all_t":first(extreme[:,slots].any(1)),
         "first_observed_finger_lag_gt5_t":first((abs(z[:,slots])>5).any(1)),
         "first_obs_finger_lag_gt_channel_t":first(gap[:,slots].any(1)),
         "first_obs_arm_lag_gt_channel_t":first(gap[:,arm].any(1)),
         "first_obs_arm_lag_gt_train_all_t":first(extreme[:,arm].any(1)),
         "first_request_finger_lag_gt_train_all_t":crossing(extreme[calls][:,slots].any(1)),
         "first_request_finger_lag_gt5_t":crossing((abs(z[calls][:,slots])>5).any(1)),
         "first_request_arm_lag_gt_train_all_t":crossing(extreme[calls][:,arm].any(1)),
         "first_request_any_gt_train_all_t":crossing(extreme[calls].any(1)),
         "first_request_any_gt_channel_t":crossing(gap[calls].any(1)),
         "first_finger_tracking_gt_1um_t":first(abs(q[1:,7]-u[:,7])>1e-6),
         "first_block_finger_tracking_mae_um":abs(q[1:b+1,7]-u[:b,7]).mean()*1e6,
         "max_processing_arm_mrad":abs(commanded[:,:7]-u[:,:7]).max()*1000 if s.processed is not None else None,
         "recovery_start_t":run_of_recovery(first((jumps>50)|(trk>5))),
         "terminal_boundary":n, "partial_last_tick":bool(s.ticks is not None and s.ticks[-1]%2),
         "peak_requested_finger_lag_z":float(abs(z[calls][:,slots]).max())}
    if s.score: row.update(s.score)
    for name,metric in (("boundary_jump",jumps[mask]),("within_jump",jumps[other]),("tracking",trk)):
        if len(metric): row.update({f"{name}_{k}_mrad":v for k,v in summary(metric).items()})
    if p is not None:
        inc=abs(np.diff(p[0,:,:7],axis=0))
        row.update(first_horizon=len(p[0]),first_plan_peak_step_mrad=inc.max()*1000,
                   first_plan_peak_axis=inc.max(0).argmax()+1,
                   first_plan_over_train=int((inc.max(1)>ref["train_max_step"]).sum()),
                   first_plan_endpoint_motion_mrad=abs(p[0,-1,:7]-q[0,:7]).max()*1000,
                   first_plan_peak_second_difference_mrad=abs(np.diff(p[0,:,:7],n=2,axis=0)).max()*1000)
    for k,t in enumerate(calls):
        stop=min(n,t+b)
        block={**key,"t":t,"s":t/s.hz,"block":k,"ticks":stop-t,"arm_mae_mrad":trk[t:stop].mean(),
            "max_arm_target_minus_pre_mrad":pre_max[t],"current_max_abs_z":peakz(t,slice(0,d)),
            "arm_lag_max_abs_z":peakz(t,arm),"finger_lag_max_abs_z":peakz(t,slots),
            "any_gt_train_max":int(extreme[t].any()),"any_gt_own_channel":int(gap[t].any()),
            "finger_lag_gt_own_channel":int(gap[t,slots].any()),
            "finger_lag_peak_um":float(abs(phys[t,slots]).max())*1e6*(1 if tm else .04),
            "joint_cmd_jump_mrad":jumps[t] if t else None,
            "joint_post_mae_mrad":trk[t]}
        if has_tail and k>0:
            old,new=overlap(p,k,b)
            dv=diffs(u[t-1],old[0],new[0],u[t],q[t,:8],q[t+1,:8])
            for name,arr in dv.items():
                block[name+"_max_mrad"]=abs(arr[:7]).max()*1000
                block[name+"_mae_mrad"]=abs(arr[:7]).mean()*1000
                block[name+"_um"]=arr[7]*1e6
            x=(new[:,:7]-old[:,:7])*1000
            block.update(overlap_steps=len(x),overlap_max_mrad=abs(x).max(),overlap_mae_mrad=abs(x).mean(),
                         overlap_steps_gt50=int((abs(x).max(1)>50).sum()),
                         overlap_min_step_max_mrad=abs(x).max(1).min(),
                         overlap_worst_joint=abs(x).max(0).argmax()+1,
                         rewrite_worst_joint=abs(x[0]).argmax()+1,
                         jump_worst_joint=abs(u[t,:7]-u[t-1,:7]).argmax()+1)
            if k==1:
                row.update(second_overlap_mae_mrad=block["overlap_mae_mrad"],
                           second_overlap_min_step_max_mrad=block["overlap_min_step_max_mrad"],
                           second_overlap_steps_gt50=block["overlap_steps_gt50"],
                           second_rewrite_worst_joint=block["rewrite_worst_joint"])
            for j in range(8):
                unit,factor=("mrad",1000) if j<7 else ("um",1e6)
                out["signed"].append({**key,"t":t,"axis":j+1,"unit":unit,
                    "old":old[0,j]*factor,"new":new[0,j]*factor,"prev":u[t-1,j]*factor,
                    "pre":q[t,j]*factor,"sent":u[t,j]*factor,"post":q[t+1,j]*factor,
                    "controller":commanded[t,j]*factor if s.processed is not None else None,
                    **{name:arr[j]*factor for name,arr in dv.items()}})
            for l,x1 in enumerate(x):
                out["overlap"].append({**key,"t":t,"offset":l,"target_t":t+l,"executed":int(t+l<n),
                    **{f"delta_J{j+1}_mrad":a for j,a in enumerate(x1)},
                    "finger_delta_um":(new[l,7]-old[l,7])*1e6,"arm_max_mrad":abs(x1).max(),
                    "arm_mae_mrad":abs(x1).mean()})
        if t in (4,8,16):
            row.update({f"t{t}_"+name:block.get(name) for name in
                ("current_max_abs_z","arm_lag_max_abs_z","finger_lag_max_abs_z","joint_cmd_jump_mrad",
                 "max_arm_target_minus_pre_mrad","new_minus_old_max_mrad","old_minus_prev_max_mrad",
                 "prev_minus_pre_max_mrad","sent_minus_new_max_mrad","joint_post_mae_mrad")})
        if t==b:
            row.update(second_finger_lag_z=block["finger_lag_max_abs_z"],second_arm_lag_z=block["arm_lag_max_abs_z"],
                       second_target_pre_mrad=pre_max[t],second_cmd_jump_mrad=jumps[t],
                       second_rewrite_mrad=block.get("new_minus_old_max_mrad"))
        out["boundaries"].append(block)
    if has_tail:
        rr=[v for v in out["boundaries"][-len(calls):] if v["t"]]
        if rr:
            x=[r["new_minus_old_max_mrad"] for r in rr]
            row.update(max_rewrite_mrad=max(x),max_rewrite_t=rr[int(np.argmax(x))]["t"],
                       max_rewrite_axis=rr[int(np.argmax(x))]["rewrite_worst_joint"],
                       first_rewrite_gt50_t=next((r["t"] for r in rr if r["new_minus_old_max_mrad"]>50),None),
                       later_rewrite_gt50=sum(v>50 for v in x[1:]),
                       later_rewrite_max_mrad=max(x[1:],default=None))
    out["episodes"].append(row)

    for j in range(4*d):
        ix=abs(z[calls,j])
        size=(1 if tm or j%d<7 else .04)
        vals=phys[calls,j].astype("d")*size
        out["per_channel"].append({**key,"role":row["condition_role"],"index":j,"lag":LAGS[j//d],"axis":j%d+1,
            "unit":"rad" if j%d<7 else "m","train_mean":ref["cm"][j]*size,"train_std":ref["cstd"][j]*size,
            "used_scale":ref["cs"][j]*size,"train_abs_z_max":ref["peak"][j],
            "request_abs_z_p50":np.median(ix),"request_abs_z_p95":np.percentile(ix,95),"request_abs_z_max":ix.max(),
            "request_physical_abs_p50":np.median(abs(vals)),"request_physical_abs_p95":np.percentile(abs(vals),95),
            "request_physical_abs_max":abs(vals).max(),"n_gt5":int((ix>5).sum()),
            "n_outside":int(gap[calls,j].sum()),"first_outside_request_t":crossing(gap[calls,j]),
            "first_outside_observed_t":first(gap[:,j]),"abs_z_t0":ix[0],
            "abs_z_t_second":ix[1] if len(ix)>1 else None,
            "abs_z_t8":abs(z[8,j]) if n>8 else None})
    # Keep the first three full plans and all measured states. Units on disk are explicit.
    if p is not None:
        for k in range(min(3,len(p))):
            for l,vec in enumerate(p[k]):
                out["plans"].append({**key,"plan_t":k*b,"index":l+s.initial_offset,"target_t":k*b+l,
                    "executed":int(l<b and k*b+l<n),**{f"joint{j+1}_rad":float(v) for j,v in enumerate(vec[:7])},
                    "finger_um":vec[7]*1e6})
    for t in range(n):
        # Post values may be sampled after just one last physics tick on OpenViTac.
        if s.task==TASK or t<4*b:
            cond={f"z{i}":v for i,v in enumerate(z[t])}
            out["steps"].append({**key,"t":t,"plan_request":int(p is not None and t%b==0),
              "pre_s":t/s.hz if s.ticks is None else s.ticks[t]/120,
              "post_s":(t+1)/s.hz if s.ticks is None else s.ticks[t+1]/120,
              **{f"{part}_J{j+1}_rad":x[j] for part,x in [("sent",u[t]),("pre",q[t]),("post",q[t+1])] for j in range(7)},
              "finger_request_raw":s.finger_target_raw[t] if s.finger_target_raw is not None else None,
              "finger_raw_unit":"m" if s.task==TASK else "command[-1,1]" if tm else "fraction",
              "finger_pre_um":q[t,7]*1e6,"finger_target_um":u[t,7]*1e6,"finger_post_um":q[t+1,7]*1e6,
              "finger_processed_um":commanded[t,7]*1e6 if s.processed is not None else None,
              "finger2_post_um":q[t+1,8]*1e6 if q.shape[1]==9 else None,
              "finger_post_residual_um":(q[t+1,7]-u[t,7])*1e6,
              "finger_motion_um":(q[t+1,7]-q[t,7])*1e6,
              "gel_peak_N":s.contact[t+1] if s.contact is not None else None,
              "item_z_mm":s.item[t+1,2]*1000 if s.item is not None else None,
              "ee_to_item_mm":np.linalg.norm(s.ee[t+1,:3]-s.item[t+1,:3])*1000 if s.item is not None else None,
              "post_mae_mrad":trk[t],"cmd_jump_mrad":jumps[t] if t else None,
              "finger_lag_z":peakz(t,slots),"arm_lag_z":peakz(t,arm),
              **{f"finger_lag{lag}_um":(q[t,7]-q[max(0,t-lag),7])*1e6 for lag in LAGS[1:]},**cond})


def aggregates(out):
    cols=("first_plan_peak_step_mrad","first_block_mae_mrad","second_block_mae_mrad",
          "third_block_mae_mrad","all_mae_mrad","second_target_pre_mrad","second_cmd_jump_mrad",
          "second_rewrite_mrad","second_finger_lag_z","second_arm_lag_z",
          "second_overlap_mae_mrad","second_overlap_min_step_max_mrad","within_jump_p95_mrad",
          "boundary_jump_p95_mrad","max_rewrite_mrad","later_rewrite_max_mrad")
    groups=defaultdict(list)
    for r in out["episodes"]:
        for outcome in ("all", "success" if r["success"] else "failure"):
            modes=[r["policy"]]+(["FM"] if r["policy"] in FM else [])
            for m in modes: groups[r["group"],r["task"],m,outcome].append(r)
    for (group,task,pol,result),rr in groups.items():
        med={}
        for k in cols:
            vals=[x[k] for x in rr if x.get(k) is not None]
            if vals:
                med[k]=np.median(vals)
                med[k+"_worst"]=max(vals)
        pop=lambda k,cut:sum(x[k]>cut for x in rr if x.get(k) is not None)
        out["grouped"].append(dict(group=group,task=task,policy=pol,outcome=result,n=len(rr),
            successes=sum(x["success"] for x in rr),with_overlap=sum(x["has_overlap"] for x in rr),
            second_finger_gt5=pop("second_finger_lag_z",5),
            second_cmd_gt50=pop("second_cmd_jump_mrad",50),second_rewrite_gt50=pop("second_rewrite_mrad",50),
            first_mae_gt5=pop("first_block_mae_mrad",5),second_mae_gt5=pop("second_block_mae_mrad",5),
            at8_finger_gt5=pop("t8_finger_lag_max_abs_z",5),at8_cmd_gt50=pop("t8_joint_cmd_jump_mrad",50),
            at8_rewrite_gt50=pop("t8_new_minus_old_max_mrad",50),**med))
    g=defaultdict(list)
    for r in out["per_channel"]:
        for mode in [r["policy"]]+(["FM"] if r["policy"] in FM else []):
            g[r["group"],r["task"],mode,r["index"]].append(r)
    for (cohort,task,mode,ix),rr in g.items():
        common=("axis","lag","unit","train_mean","train_std","used_scale","train_abs_z_max")
        time=[v["first_outside_request_t"] for v in rr if v["first_outside_request_t"] is not None]
        out["channels"].append(dict(group=cohort,task=task,policy=mode,index=ix,episodes=len(rr),
            **{k:rr[0][k] for k in common},episodes_outside=len(time),earliest_request_t=min(time,default=None),
            episodes_gt5=sum(x["n_gt5"]>0 for x in rr),
            **{k:(max if k.endswith("max") else np.median)([r[k] for r in rr])
               for k in rr[0] if k.startswith("request_")}))


def gaps(out):
    # Outcome and sparse saturation logs are not continuous receiver states.
    items=[]
    def record(t,m,s,scope,look,r,path,reason):
        z=path.parent/f"seed{s:05d}_clipped_actions.npz"
        d={}
        if r["clipping"]["clipped_steps"]:
            validate(checksum(z)==r["clipping"]["sha256"],"sparse log mismatch")
            with np.load(z) as f:
                steps=f["steps"]-1
                raw=f["raw_targets"]
                for time in (0,4,8):
                    if (steps==time).any():
                        d[f"t{time}_raw_clip"]=raw[steps==time,7][0]
                d.update(first_clip_t=int(steps[0]),peak_clipped_abs_grip=abs(raw[:,7]).max())
        items.append(dict(group=scope,look=look,task=t,policy=m,scene=s,success=int(r["success"]),steps=r["steps"],
            source=str(path),sha256=checksum(path),available="outcome + sparse clipped commands",missing=reason,**d))
    for e in js(R/"reports/failure_analysis.json")["episodes"]:
        if e["evidence"]=="trajectory": continue
        p=Path(e["source"])
        r=next(x for x in js(p)["episodes"] if x["seed"]==e["scene_seed"])
        from report_tacmind_trials import clipping
        r["clipping"]=clipping(p.parent,r)
        record(e["task"],e["policy"],e["scene_seed"],"nominal","nominal",r,p,"states, complete commands, chunks")
    for look,x in js(R/"tacmind_generalization/results.json")["runs"].items():
        if look=="nominal": continue
        for m,v in x["trials"].items():
            p=T/"l20"/x["source"]/"recog/07"/m/"results.json"
            validate(v["results_sha256"]==checksum(p),"preset data")
            for e in v["episodes"]:
                record("recog/07",m,e["seed"],"preset",look,e,p,"states, complete commands, chunks")
    validate(len(items)==290,"sparse coverage")
    out["sparse"]=items


def analyze(refs,stream,outdir,baseline=True):
    out=defaultdict(list)
    for s in stream:
        breakdown(s,refs[s.task],out)
    aggregates(out)
    if baseline:
        gaps(out)
        out["expert_replay"]=replay_reference()
        validate(Counter(r["group"] for r in out["episodes"])==
            {"nominal":176,"diagnostic_repeat":12,"expert":2},"cohort sizes")
        u=[x for x in out["episodes"] if x["task"]==TASK]
        counts={m:sum(x["success"] for x in u if x["policy"]==m) for m in (*FM,"act","diffusion")}
        validate(len(u)==30 and counts==dict(vision=0,parallel=0,query=0,hybrid=0,act=5,diffusion=4),"outcomes")
        hist=dict(first_block_mae_mrad=.226,second_block_mae_mrad=38.60,all_mae_mrad=222.83,
                  second_target_pre_mrad=228.)
        for k,prev in hist.items():
            value=np.median([x[k] for x in u if x["policy"] in FM])
            out["reproduction"].append(dict(metric=k,previous_mrad=prev,recomputed_mrad=value,
                difference_mrad=value-prev))
    outdir.mkdir(exist_ok=False,parents=True)
    for name,rows in out.items():
        table(outdir/(name+".csv"),rows)
    print({k:len(v) for k,v in out.items()},flush=True)
    return out


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inventory",type=Path,default=R/"reports/artifacts_final.json")
    p.add_argument("--reference",type=Path,help="reuse previously verified training statistics")
    a=p.parse_args()
    inventory=js(a.inventory)
    archived=js(R/"reports/artifacts_final.json")
    validate({k:v for k,v in inventory.items() if k!="revision"}==
             {k:v for k,v in archived.items() if k!="revision"},"original inventory changed")
    validate(git("-C",U/"UniVTAC","rev-parse","HEAD")==REV and
             not git("-C",U/"UniVTAC","status","--porcelain"), "UniVTAC version")
    ref=a.reference if a.reference else a.out/"training_reference"
    if not a.reference:
        fit(ref,inventory)
    refs=js(ref/"training.json")
    for task,r in refs.items():
        validate(r["weights"]=={m["mode"]:m["checkpoint"] for m in inventory["models"]
                if m["task"]==task and m["seed"]==0 and m["mode"] in FM},"reference checkpoints")
    dest=a.out/"observed"
    analyze(refs,traces(inventory),dest)
    save_json(dest/"manifest.json",dict(revision=git("rev-parse","HEAD"),baseline=BASE,source=checksum(__file__),
        reference=checksum(ref/"training.json"),inventory=checksum(a.inventory),argv=sys.argv,
        receipt={x.name:checksum(x) for x in dest.glob("*.csv")},
        episode_unit="one run. Multi-episode percentiles summarize episode percentiles, max is across episodes",
        screening="50 mrad command or plan change, 5 mrad post MAE and absolute z above 5 are diagnostics only."))


if __name__=="__main__":
    run()
