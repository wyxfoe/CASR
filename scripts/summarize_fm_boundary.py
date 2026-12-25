"""Compact outcome-stratified tables. Percentiles are computed within each rollout first."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
from fm_boundary_audit import TASK, FM, checksum, validate, js, table, save_json
from verify_fm_campaign import qualify


def typed(s):
    if s in ("",None):
        return None
    if s in ("True","False"):
        return s=="True"
    try:
        return float(s) if any(v in s for v in ".eE") else int(s)
    except ValueError:
        return s


def read_csv(path):
    with path.open() as f:
        for r in csv.DictReader(f):
            yield {k:typed(v) for k,v in r.items()}


def key(r):
    return tuple(r[k] for k in ("group","task","policy","scene"))


def classify(e,bd):
    prefix=e["prefix"]
    common=("group","task","policy","scene","success","steps","hz","prefix","prefix_start","condition_role",
       "has_overlap","first_pre_max_mrad","first_plan_peak_step_mrad","first_plan_peak_second_difference_mrad",
       "first_block_mae_mrad","second_block_mae_mrad","third_block_mae_mrad","all_mae_mrad",
       "second_target_pre_mrad","second_rewrite_mrad","second_cmd_jump_mrad",
       "second_overlap_mae_mrad","second_overlap_steps_gt50","second_rewrite_worst_joint",
       "peak_requested_finger_lag_z","second_finger_lag_z","second_arm_lag_z","first_block_finger_tracking_mae_um",
       "first_finger_tracking_gt_1um_t","first_observed_finger_lag_gt_train_all_t",
       "first_request_finger_lag_gt_train_all_t","first_request_finger_lag_gt5_t","first_request_arm_lag_gt_train_all_t",
       "first_rewrite_gt50_t","first_jump_gt50_t","first_mae_gt5_t","recovery_start_t","terminal_boundary",
       "worst_joint_mae_axis","worst_joint_mae_mrad","max_rewrite_mrad","max_rewrite_t","max_rewrite_axis",
       "within_jump_median_mrad","boundary_jump_median_mrad","boundary_jump_max_mrad","within_jump_max_mrad",
       "peak_post_step_mae_mrad","later_rewrite_gt50","stage","train_max_abs_z","train_peak_increment_mrad",
       "max_processing_arm_mrad","source","hash")
    row={k:e.get(k) for k in common}
    validate([b["t"] for b in bd]==list(range(0,e["steps"],prefix)),"boundary coverage")
    second=bd[1]
    for pre,ix in (("replan2",1),("lag8",8//prefix)):
        for k in ("t","s","current_max_abs_z","arm_lag_max_abs_z","finger_lag_max_abs_z","finger_lag_peak_um",
                  "prev_minus_pre_max_mrad","old_minus_prev_max_mrad","new_minus_old_max_mrad","sent_minus_new_max_mrad",
                  "sent_minus_prev_max_mrad","joint_cmd_jump_mrad","joint_post_mae_mrad"):
            row[pre+"_"+k]=bd[ix].get(k)
    for title,cond in (("finger_gt5",lambda r:r["finger_lag_max_abs_z"]>5),
        ("finger_gt_train",lambda r:r["finger_lag_max_abs_z"]>e["train_max_abs_z"]+1e-5),
        ("rewrite_gt50",lambda r:(r["new_minus_old_max_mrad"] or 0)>50),
        ("rewrite_and_finger",lambda r:(r["new_minus_old_max_mrad"] or 0)>50 and r["finger_lag_max_abs_z"]>5),
        ("rewrite_gt_train_step",lambda r:(r["new_minus_old_max_mrad"] or 0)>e["train_peak_increment_mrad"]),
        ("jump_gt50",lambda r:(r["joint_cmd_jump_mrad"] or 0)>50)):
        if title.startswith("rewrite") and not e["has_overlap"]:
            continue
        times=[r["t"] for r in bd[1:] if cond(r)]
        row["count_"+title]=len(times)
        row["first_boundary_"+title]=times[0] if times else None
    row["failure_observed_t"]=None if e["success"] else e["terminal_boundary"]
    if e["has_overlap"]:
        row["later_first_rewrite_gt50_t"]=next((b["t"] for b in bd[2:]
            if b["new_minus_old_max_mrad"]>50),None)
    row["later_first_boundary_jump_gt50_t"]=next((b["t"] for b in bd[2:]
        if b["joint_cmd_jump_mrad"]>50),None)
    row["terminal_sim_s"]=e["steps"]/e["hz"]-(1/120 if e["partial_last_tick"] else 0.)
    row["post_recovery_alarm_boundary"]=next((x["t"] for x in bd if e["recovery_start_t"] is not None
        and x["t"]>=e["recovery_start_t"]+prefix and (x["joint_post_mae_mrad"]>5 or x["joint_cmd_jump_mrad"]>50)),None)
    if e["task"]==TASK:
        row.update(qualify(e))
        row.update(jump2_worst_axis=second["jump_worst_joint"])
    return row


def strata(rows):
    g=defaultdict(list)
    for r in rows:
        modes=[r["policy"]]+(["FM"] if r["policy"] in FM else [])
        for m in modes:
            for outcome in ("all","success" if r["success"] else "failure"):
                g[r["group"],r["task"],m,outcome].append(r)
    for (group,task,mode,outcome),rr in g.items():
        s=dict(group=group,task=task,mode=mode,outcome=outcome,n=len(rr),n_success=sum(r["success"] for r in rr),
               n_overlap=sum(r["has_overlap"] for r in rr),prefix=rr[0]["prefix"],hz=rr[0]["hz"],
               train_peak_z=rr[0]["train_max_abs_z"],train_peak_step_mrad=rr[0]["train_peak_increment_mrad"])
        for k in ("first_block_mae_mrad","second_block_mae_mrad","all_mae_mrad","max_rewrite_mrad",
                  "max_processing_arm_mrad",*(k for k in rr[0] if k.startswith(("replan2_","lag8_")))):
            v=[r[k] for r in rr if r.get(k) is not None]
            if v:
                s[k+"_median"]=float(np.median(v))
                s[k+"_max"]=max(v)
        for k in ("count_finger_gt5","count_finger_gt_train","count_rewrite_gt50","count_rewrite_and_finger",
                  "count_rewrite_gt_train_step","count_jump_gt50"):
            if k in rr[0]:
                s["n_"+k[6:]]=sum(bool(r[k]) for r in rr)
        for p in ("replan2","lag8"):
            for k,limit in (("finger_lag_max_abs_z",5),("joint_cmd_jump_mrad",50),("new_minus_old_max_mrad",50)):
                v=[r[p+"_"+k] for r in rr if r[p+"_"+k] is not None]
                if v:
                    s[p+"_n_gt"+str(limit)+"_"+k]=sum(x>limit for x in v)
        yield s



def finger_parts(rr):
    """Build signed mechanical contributions before applying normalization. u[-1] is defined as q[0]."""
    groups=defaultdict(list)
    for r in rr:
        groups[r["group"],r["policy"],r["scene"]].append(r)
    for (g,p,s),values in groups.items():
        validate([v["t"] for v in values]==list(range(9)),"incomplete first block")
        q=np.array([v["finger_pre_um"] for v in values])
        u=np.array([q[0]]+[v["finger_target_um"] for v in values[:-1]])
        err=q-u
        for t in range(1,9):
            for lag in (1,4,8):
                i=max(0,t-lag)
                initial=(u[1]-u[0]) if i==0 else 0.
                increment=u[t]-u[max(1,i)]
                tracking=err[t]-err[i]
                motion=q[t]-q[i]
                normalized=values[t][{1:"z15",4:"z23",8:"z31"}[lag]]
                np.testing.assert_allclose(initial+increment+tracking,motion,atol=1e-8,rtol=0)
                yield dict(group=g,policy=p,scene=s,t=t,lag=lag,used_by_fm=int(t==8 and p in FM),
                     initial_request_minus_reset_um=initial,subsequent_command_delta_um=increment,
                     residual_change_um=tracking,actual_motion_um=motion,
                     largest_component=["initial","command","residual"][int(np.argmax(abs(np.array(
                        [initial,increment,tracking]))))],projected_z=normalized)


def build(root,runs,out):
    rows,axes,b2,ch,proofs,firsts=[],[],[],[],[],[]
    for name in ("observed",*runs):
        d=root/name
        meta=js(d/"manifest.json")
        proofs.append(dict(name=name,sha=checksum(d/"manifest.json")))
        hashes=meta["receipt"] if name=="observed" else meta["files"]
        for f,h in hashes.items():
            validate(checksum(d/f)==h,"unverified derived file "+f)
        bd=defaultdict(list)
        for r in read_csv(d/"boundaries.csv"):
            bd[key(r)].append(r)
            if r["t"] in (r["prefix"],8):
                b2.append(r)
        for r in read_csv(d/"episodes.csv"):
            rows.append(classify(r,bd[key(r)]))
        for r in read_csv(d/"signed.csv"):
            if r["t"] in (r["prefix"],8):
                axes.append(r)
        for r in read_csv(d/"channels.csv"):
            if r["policy"]=="FM":
                ch.append(r)
        for r in read_csv(d/"steps.csv"):
            if r["task"]==TASK and r["t"]<=8:
                firsts.append({k:v for k,v in r.items() if k in
                    ("group","policy","scene","success","t","pre_s","post_s","finger_target_um","finger_pre_um",
                     "finger_post_um","finger2_post_um","finger_post_residual_um","finger_motion_um",
                     "finger_lag_z","finger_lag1_um","finger_lag4_um","finger_lag8_um","arm_lag_z","item_z_mm",
                     "post_mae_mrad","cmd_jump_mrad","z15","z23","z31")})
    out.mkdir(parents=True,exist_ok=False)
    for k,v in (("per_episode",rows),("cross",list(strata(rows))),("signed_early",axes),
                ("early_boundaries",b2),("fm_channels",ch),("uni_first_steps",firsts)):
        table(out/(k+".csv"),v)
    table(out/"finger_sources.csv",list(finger_parts(firsts)))
    # A clip receipt alone cannot identify the first plan or the measured controller response.
    sparse=defaultdict(list)
    for x in read_csv(root/"observed/sparse.csv"):
        sparse[x["group"],x["task"],x["look"],x["policy"]].append(x)
    table(out/"gaps.csv",[dict(group=k[0],task=k[1],look=k[2],policy=k[3],n=len(rr),
        success=sum(r["success"] for r in rr),n_overlap=0,n_tracking=0,
        first_clipped_earliest=min((r["first_clip_t"] for r in rr if r["first_clip_t"] is not None),default=None),
        raw_grip_abs_max=max((r["peak_clipped_abs_grip"] for r in rr if r["peak_clipped_abs_grip"] is not None),default=None),
        missing=rr[0]["missing"]) for k,rr in sparse.items()])
    save_json(out/"manifest.json",dict(source=checksum(__file__),inputs=proofs,argv=sys.argv,
        files={p.name:checksum(p) for p in out.glob("*.csv")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--runs",nargs="*",default=[])
    args=p.parse_args()
    build(args.root,args.runs,args.out)
