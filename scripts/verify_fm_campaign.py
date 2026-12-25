"""Validate one sealed Vision-only acquisition against the original and the online receipt."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import torch

from fm_boundary_audit import (U, TASK, checksum, validate, js, save_json, table, first,
                               univtac, analyze, physical_condition, git)
from fm_vision_probe import controlled
from report_univtac import local_pose, rotation
from train_tacmind import noise
from univtac_data import SEEDS, REV


def read_npz(path):
    with np.load(path) as f:
        return dict(f)


def scene_delta(a,b):
    """a is the reference. Boundary 0 follows the official grasp and lift."""
    result={}
    for k in ("item","ee","orange","green"):
        va,vb=a[k][0].astype(float),b[k][0].astype(float)
        result[k+"_mm"]=np.linalg.norm(va[:3]-vb[:3])*1000
        diff=rotation(va[3:]).T@rotation(vb[3:])
        result[k+"_angle_deg"]=np.degrees(np.arccos(np.clip((np.trace(diff)-1)/2,-1,1)))
    d=(b["q"][0].astype(float)-a["q"][0])
    result.update(arm_mrad=abs(d[:7]).max()*1e3,finger_um=abs(d[7:]).max()*1e6,
                  first_cmd_mrad=abs(a["target"][0,:7]-b["target"][0,:7]).max()*1000,
                  first_cmd_finger_um=abs(a["target"][0,7]-b["target"][0,7])*1e6,
                  first_plan_mrad=abs(a["predicted"][0,:,:7]-b["predicted"][0,:,:7]).max()*1000,
                  first8_max_arm_state_mrad=abs(b["q"][:9,:7]-a["q"][:9,:7]).max()*1000,
                  first8_max_finger_state_um=abs(b["q"][:9,7:]-a["q"][:9,7:]).max()*1e6,
                  **{f"delta_q0_{k+1}_SI":x for k,x in enumerate(d)})
    return result


def inspect_request(d,seed,z,src,proof,ref,variant):
    cond=physical_condition(z["q"],False)
    norm={k:torch.as_tensor(ref[k],dtype=torch.float32) for k in ("cm","cs","ym","ys")}
    rows=[]
    for k,y in enumerate(z["predicted"]):
        t=8*k
        p=src/f"{seed}_{t}.npz"
        sha=checksum(p)
        record=proof["receipts"][p.name]
        validate(record["sha256"]==sha and record["weights"]==ref["weights"]["vision"],"packet integrity")
        a=read_npz(p)
        np.testing.assert_array_equal(a["state"],z["q"][np.maximum(0,t+np.arange(-8,1)),:8])
        np.testing.assert_array_equal(a["condition"][0],cond[t])
        np.testing.assert_array_equal(a["eps"][0],noise(0,TASK,seed,t).numpy())
        c=torch.from_numpy(a["condition"])
        for key,mode in (("x_native","native"),("x",variant)):
            x=controlled(c,norm,mode)
            np.testing.assert_array_equal(a[key],x.numpy())
        validate(a["vis"].shape==(1,64,1024) and a["tact"].shape==(1,16,512),"encoder shape")
        np.testing.assert_array_equal(a["output_z"]*norm["ys"].numpy()+norm["ym"].numpy(),a["output"])
        u=a["output"][0].copy()
        u[:,7]*=.04
        np.testing.assert_array_equal(u,a["physical"])
        np.testing.assert_array_equal(u,y)
        if t<=16:
            np.testing.assert_array_equal(a["eps"][0],a["call_inputs"][0])
            np.testing.assert_array_equal(a["output_z"][0],a["ends"][-1])
            np.testing.assert_allclose(a["call_times"],np.arange(20)*.05,atol=1e-7)
        rows.append(dict(scene=seed,t=t,variant=variant,sha256=sha,edits=int((a["x"]!=a["x_native"]).sum()),
                    z_arm_target_peak=abs(a["output_z"][0,:,:7]).max(),z_finger_target_peak=abs(a["output_z"][0,:,7]).max(),
                    **{f"{q}_{i}":v for q in ("condition","x_native","x") for i,v in enumerate(a[q][0])}))
    return rows


def qualify(row):
    """Fixed before starting the acquisition. Do not let task success change the continuity criterion."""
    r=row
    early=r["second_rewrite_mrad"]<=20 and r["second_cmd_jump_mrad"]<=25 and r["second_block_mae_mrad"]<=1
    later=(r["later_rewrite_gt50"]>0 or r["boundary_jump_max_mrad"]>50 or
           r["within_jump_max_mrad"]>50 or r["peak_post_step_mae_mrad"]>5)
    return dict(strict_second=int(early),any_alarm=int(later),tracking_full=int(r["all_mae_mrad"]<=1.1),
                strict_all=int(early and not later and r["all_mae_mrad"]<=1.1))


def inspect_controller(k,z,c,goal):
    n=len(z["target"])
    np.testing.assert_array_equal(c["physics"],z["physical"])
    ids=[0,1,2,3,4,5,6,7,7]
    sent=z["target"][:,ids].astype(float)
    after=z["q"][1:].astype(float)
    stats=dict(scene=k,steps=n,joint_order=" ".join(c["joint_names"]),max_target_vel_rad_s=abs(c["velocity_target"][1:,:7]).max(),
          max_finger_target_vel_m_s=abs(c["velocity_target"][1:,7:]).max(),
          arm_kp=c["stiffness"][0,0],arm_kd=c["damping"][0,0],finger_kp=c["stiffness"][0,7],finger_kd=c["damping"][0,7])
    for name in ("receiver","sim_buffer","adopted"):
        delta=c[name][1:]-sent
        validate(np.isfinite(delta).all(),"controller telemetry")
        stats.update({name+"_max_arm_mrad":abs(delta[:,:7]).max()*1000,
                      name+"_max_finger_um":abs(delta[:,7:]).max()*1e6})
    post=(after-c["adopted"][1:])
    stats["physx_tracking_mae_mrad"]=abs(post[:,:7]).mean()*1000
    press=c["press_mm"]
    validate(np.isfinite(press).all(),"missing indentation maps")
    d,cos=local_pose(z["item"],z[goal][0])
    err=np.linalg.norm(d,axis=1)
    xy=(abs(d[:,:2])<.02).all(1)
    h=abs(d[:,2])<.01
    bilateral=press.min(1)>0
    ee_gap=np.linalg.norm(z["item"][:,:3]-z["ee"][:,:3],axis=1)
    stats.update(minimum_bilateral_peak_first9_mm=press[:9].min(),
        press0_l=press[0,0],press0_r=press[0,1],press_end_l=press[-1,0],press_end_r=press[-1,1],
        n_any_press=int((press.max(1)>0).sum()),n_bilateral=int(bilateral.sum()),
        first_no_pressure_boundary=first(press.max(1)==0),
        initial_object_to_ee_mm=ee_gap[0]*1e3,final_object_to_ee_mm=ee_gap[-1]*1e3,
        first_xy=first(xy),first_z=first(h),min_target_mm=err.min()*1000,
        end_xy_max_mm=abs(d[-1,:2]).max()*1000,end_abs_z_mm=abs(d[-1,2])*1000,
        end_cos=cos[-1],end_z_world_mm=z["item"][-1,2]*1e3)
    bystep=[]
    for t in range(n):
        bystep.append(dict(scene=k,t=t,pressure_pre_l=press[t,0],pressure_pre_r=press[t,1],
            pressure_post_l=press[t+1,0],pressure_post_r=press[t+1,1],goal_mm=err[t+1]*1000,
            upright=cos[t+1],height_error_mm=d[t+1,2]*1000,xy_ok=int(xy[t+1]),z_ok=int(h[t+1]),
            tilt_ok=int(cos[t+1]>.965),ee_gap_mm=ee_gap[t+1]*1000,
            **{f"{name}_J{j+1}_SI":a for name,x in (
                ("sent",sent[t]),("receiver",c["receiver"][t+1]),("buffer",c["sim_buffer"][t+1]),
                ("physx",c["adopted"][t+1]),("measured",after[t]),("error",post[t])) for j,a in enumerate(x)}))
    return stats,bystep


def verify(root,name,out,pair=None):
    sim=U/"output"/name
    src=root/name
    proof=js(src/"inputs.json")
    plan=js(sim/"plan.json")
    original=js(U/"output/control02/plan.json")
    done=js(sim/"complete.json")
    variant=plan["variant"]
    refs=js(root/"training_reference/training.json")
    ref=refs[TASK]
    validate(variant in ("native","physical_zero") and proof["variant"]==variant and plan["upstream"]==REV and
             plan["task"]==TASK and plan["train_seed"]==0 and plan["cases"]==[[i,"vision"] for i in SEEDS]
             and plan["weights"]==original["weights"]==ref["weights"],"scope changed")
    validate(int((sim/"exit_code").read_text())==int((root/(name+".exit")).read_text())==0 and
             (sim/"verified").read_text().strip()=="fm_"+variant and (sim/"source.sha256").read_text().strip()
             ==plan["archive"]==proof["archive"],"unsealed simulation or worker")
    validate(done["plan"]==checksum(sim/"plan.json") and done["inputs"]==checksum(src/"inputs.json")
             and len(done["results"])==done["episodes"]==5,"broken link")
    rev=(root/(name+".revision")).read_text().strip()
    for key,h in plan["implementation"].items():
        blob=git("rev-parse",f"{rev}:scripts/{key}")
        validate(git("hash-object","scripts/"+key)==blob and checksum("scripts/"+key)==h,"implementation changed "+key)
    validate(plan["config"]==original["config"]==checksum(U/"UniVTAC/task_config/clean51.yml")
             and all(plan["implementation"][k]==v for k,v in original["implementation"].items())
             and all(checksum(U/"UniVTAC"/k)==v for k,v in plan["simulator"].items()),"historical contract mismatch")
    validate(proof["worker"]==plan["implementation"]["fm_boundary_worker.py"] and
             proof["probe"]==plan["implementation"]["fm_vision_probe.py"],"different model code")
    for key in ("step_lim","label","offset","horizon","prefix","clock","decimation","seeds"):
        validate(original[key]==plan[key],"setting changed "+key)
    compare=["control02"]
    if pair:
        base=js(U/"output"/pair/"plan.json")
        validate(variant=="physical_zero" and base["variant"]=="native" and base["weights"]==plan["weights"] and
                 base["implementation"]==plan["implementation"] and base["simulator"]==plan["simulator"],
                 "contemporaneous pairing")
        compare.append(pair)
    stream,requests,initial,controllers,steps,resets=[],[],[],[],[],[]
    for seed in SEEDS:
        key=f"{seed}_vision"
        folder=sim/key
        p=folder/"controller.npz"
        r=done["results"][key]
        receipt=done["controller"][key]
        validate(js(folder/"controller.json")==receipt and receipt["file"]==checksum(p)
                 and receipt["result"]==checksum(folder/"result.json") and js(folder/"result.json")==r
                 and r["scene"]==seed and r["policy"]=="vision","state recording")
        tr=univtac(folder,name,ref["weights"]["vision"])
        z=read_npz(tr.path)
        c=read_npz(p)
        for other in compare:
            old=U/"output"/other/key
            m=js(old/"result.json")
            validate(m["files"]["trajectory.npz"]==checksum(old/"trajectory.npz"),"changed comparison")
            w=read_npz(old/"trajectory.npz")
            initial.append(dict(scene=seed,reference=other,current=name,same_choice=int(r["choice"]==m["choice"]),
                                same_goal=int(r["goal"]==m["goal"]),**scene_delta(w,z)))
        resets.append(dict(scene=seed,choice=r["choice"],goal=r["goal"],physical_reset=int(z["physical"][0]),
                     **{f"{a}_{j}":v for a in ("q","item","ee","orange","green") for j,v in enumerate(z[a][0])}))
        requests.extend(inspect_request(folder,seed,z,src,proof,ref,variant))
        stats,series=inspect_controller(seed,z,c,r["goal"])
        tr.processed=c["adopted"][1:]
        controllers.append(stats)
        steps.extend(series)
        stream.append(tr)
    validate(done["calls_this_run"]==len(requests)==len(proof["receipts"]),"packet count")
    validate(done["successes"]==sum(x.success for x in stream),"success count")
    records=analyze(refs,stream,out,False)
    scores=[]
    for r,c in zip(records["episodes"],controllers):
        ss=[v for v in requests if v["scene"]==r["scene"]]
        stats=dict(n_edited_requests=sum(a["edits"]>0 for a in ss),first_edit_t=next((a["t"] for a in ss if a["edits"]),None))
        scores.append({**r,**qualify(r),**stats,**c})
    # The generic channel tables describe the physical sensor projection before any treatment.
    for k,rows in (("requests",requests),("comparison",initial),("reset",resets),("controller",steps),
                   ("decisions",scores)):
        table(out/(k+".csv"),rows)
    save_json(out/"manifest.json",dict(revision=rev,script=checksum(__file__),argv=sys.argv,
        receipt=checksum(sim/"complete.json"),simulation=str(sim),packets=str(src),inputs=done["inputs"],
        pre_registration=checksum("docs/results/fm_boundary/PREREGISTRATION.md"),plan=plan,
        reference=checksum(root/"training_reference/training.json"),
        episodes=len(scores),successes=done["successes"],strict_second=sum(r["strict_second"] for r in scores),
        strict_all=sum(r["strict_all"] for r in scores),files={v.name:checksum(v) for v in out.glob("*.csv")},
        units="rad, m, pressures are maximum positive indentation in mm. x_native is raw projected z. x enters FM."))
    for r in scores:
        print(name,r["scene"],r["success"],r["stage"],[round(r[k],3) for k in
              ("second_rewrite_mrad","second_cmd_jump_mrad","second_block_mae_mrad","all_mae_mrad","max_rewrite_mrad",
               "adopted_max_arm_mrad","adopted_max_finger_um")],r["strict_all"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--pair",help="paired native lossless run")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    verify(a.root,a.name,a.out,a.pair)
