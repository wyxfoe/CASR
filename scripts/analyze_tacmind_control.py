"""Derive observable contact, lift and alignment evidence without changing an official score."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import zipfile
import numpy as np

from casr_movie import (read,write,require,sha,Movie,lines,fit,verify,save_preview,AQUA,AMBER,GREY,RED,GREEN)
from render_tacmind import (ROOT,BASE,ORDER,LABEL,TITLE,VIEWS,rgb,focus,grip_event,rot,reset_comparison)
from report_physical import first_run,table
from tacmind_rollout import RECOG,INSERTION,SEEDS,MODES


def at(i,hz=20):
    return None if i is None else round(float(i)/hz,6)


def classify_contact(a,minimum=5,separation=10):
    """Return inclusive ranges in physics-tick units (ticks 1..T). Ignore isolated impulses."""
    x = np.asarray(a,dtype=bool)
    edges = np.diff(np.r_[0,x,0])
    ranges = []
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if b-a<minimum:
            continue
        if ranges and a-ranges[-1][1]<separation:
            ranges[-1][1] = int(b)
        else:
            ranges.append([int(a)+1,int(b)])
    return ranges


def force(z,kind):
    values = np.linalg.norm(z[kind+"_force_w"][1:],axis=-1)
    require(values.shape[:3]==(len(z["raw_targets"]),5,2) and np.isfinite(values).all(),
            "invalid substep force history")
    return values.reshape(-1,2,values.shape[-1])


def path_shift(ee,t):
    """Descriptive local turn at first sustained contact, using a symmetric 250 ms window."""
    if t is None or t<5 or t+5>=len(ee):
        return None
    a = ee[t]-ee[t-5]
    b = ee[t+5]-ee[t]
    ua,ub = np.linalg.norm(a),np.linalg.norm(b)
    if min(ua,ub)<.005:
        return None
    return float(np.rad2deg(np.arccos(np.clip((a@b)/(ua*ub),-1,1))))


def recog(z,trace,goals):
    """Identity is determined by the original per-body filter order, never by object array position 0."""
    names = trace["object_names"]
    target = trace["scene_keys"].index("object")
    require(names[target]==trace["score"]["goals"][0]["ref_obj"]=="cap_horizontal" and
            [s.split("/")[-1] for s in trace["filters"]]==names,"wrong identity or contact map")
    obj = z["objects"][:,:,:3]
    ee = z["ee"][:,:3]
    pad = force(z,"gel")
    housing = force(z,"case")
    require(obj.shape[1]==pad.shape[-1]==housing.shape[-1]==len(names),"unmatched object stream")
    touches,choices = [],[]
    evidence = {}
    for j,name in enumerate(names):
        ranges = classify_contact((pad[:,:,j]>0).any(1))
        touches.extend((a,b,name) for a,b in ranges)
        # Height alone can also be a rebound. Require pad or housing contact and proximity throughout.
        contact = np.maximum(pad[:,:,j],housing[:,:,j]).reshape(len(obj)-1,5,2).max(1)>0
        rise = obj[:,j,2]-obj[0,j,2]
        delta = np.linalg.norm(obj[:,j]-ee,axis=1)
        held = (rise>=.015)&(delta<=.060)&np.r_[False,contact.any(1)]
        start = first_run(held,3)
        if start is not None:
            choices.append((start,name))
        end = np.linalg.norm(obj[-1,j,:2]-z["destination"][-1,:2])
        evidence[name] = dict(contact_ticks=ranges,first_lift_s=at(start),max_rise_mm=float(rise.max()*1e3),
                 peak_gel_N=float(pad[:,:,j].max()),peak_case_N=float(housing[:,:,j].max()),
                 bilateral_held_samples=int((held[1:]&contact.all(1)).sum()),distance_xy_at_end_mm=float(1e3*end))
    touches.sort()
    choices.sort()
    t = touches[0][0] if touches else None
    trial = trace["task"]
    correct = names[target]
    first_touch = touches[0][2] if touches else None
    if len(touches)>1 and touches[1][0]==t:
        first_touch = "simultaneous"
    first_lift,choice = choices[0] if choices else (None,None)
    if len(choices)>1 and choices[1][0]==first_lift:
        choice = "simultaneous"
    effective = t is not None
    target_selected = choice==correct
    wrong = choice is not None and choice not in ("simultaneous",correct)
    picked_target = any(n==correct for i,n in choices)
    release = [bool(m.get("target_released")) and "distance_error_m" in m for m in goals]
    success = bool(z["success"].any())
    if success:
        stage = "success"
    elif wrong:
        stage = "wrong_cap_lifted"
    elif not picked_target:
        stage = ("contact_no_lift" if effective else "no_sustained_gel_contact")
        if choice=="simultaneous":
            stage = "ambiguous_multiple_caps"
    elif any(release):
        stage = "goal_reached_not_stable"
    else:
        stage = "target_lifted_no_verified_placement"
    contact_s = at(t,100)
    select_s = at(first_lift)
    dt = round(select_s-contact_s,5) if effective and first_lift is not None and select_s>=contact_s else None
    turn = path_shift(ee,(t+4)//5 if t is not None else None)
    summary = dict(failure_stage=stage,effective_gel_contact=effective,any_gel_load=bool((pad>0).any()),
         target_gel_contact=bool(evidence[correct]["contact_ticks"]),first_contact_s=contact_s,
         first_touched=first_touch,contact_events=len(touches),distinct_caps_touched=len(set(x[2] for x in touches)),
         contacts_before_lift=sum(first_lift is None or a<=first_lift*5 for a,_,_ in touches),
         exploration_sequence=" > ".join(n for a,b,n in touches),selected=choice,
         grasp=bool(choices),target_grasp=picked_target,correct_choice=target_selected,wrong_choice=wrong,
         first_selection_s=select_s,contact_to_selection_s=dt,
         different_cap_after_contact=(choice!=first_touch) if dt is not None and
               "simultaneous" not in (first_touch,choice) else None,
         local_turn_deg=turn,first_correct_release_s=at(first_run(release)+1) if any(release) else None,
         released_at_goal=any(release),stable_correct_placement=success,
         peak_target_rise_mm=evidence[correct]["max_rise_mm"],peak_target_gel_N=evidence[correct]["peak_gel_N"],
         target_final_xy_mm=evidence[correct]["distance_xy_at_end_mm"])
    return summary,dict(objects=evidence,first_lifts=choices,contacts=touches,official_final=goals[-1])


def event(z,i):
    if i is None:
        return None
    return dict(step=int(i),seconds=at(i),ee=z["ee"][i],joints=z["joints"][i],plug=z["plug_pose"][i],
                socket=z["socket_pose"][i],gel_N=z["gel_peak_N"][i],case_N=z["case_peak_N"][i],
                opening_mm=float(z["actual_opening_m"][i]*1e3),
                axial_mm=float(z["axial_m"][i]*1000),radial_mm=float(z["radial_m"][i]*1000),
                angle_deg=float(np.rad2deg(z["orientation_rad"][i])))


def insertion(z,trace,goals,mesh,expert,exact):
    task = trace["task"]
    success = bool(z["success"].any())
    dynamic = task=="dynamic/00"
    goal = trace["score"]["goal"]
    radial = z["radial_m"]*1000.
    axial = z["axial_m"]*1000.
    phi = np.rad2deg(z["orientation_rad"])
    tolerance = 1000*goal["success_radial_tolerance_m" if dynamic else "xy_threshold"]
    near = first_run(mesh<=.2)
    crossing = first_run(mesh<=1e-6)
    closest = int(np.argmin(z["goal_distance_m"]))
    by_axis = first_run(axial<=35.)
    motion = np.linalg.norm(z["plug_pose"][:,:3]-z["plug_pose"][0,:3],axis=1)*1000
    drift = None
    different = None
    if expert is not None and exact and trace["mode"]!="expert":
        n = min(len(expert["joints"]),len(z["joints"]))
        delta = np.linalg.norm(z["plug_pose"][:n,:3]-expert["plug_pose"][:n,:3],axis=1)
        drift = first_run(delta>=.010,5)
        different = first_run(np.max(np.abs(z["applied_targets"][:n-1,:7]-
                                                         expert["applied_targets"][:n-1,:7]),axis=1)>.050,5)
    both = (np.maximum(z["gel_peak_N"],z["case_peak_N"])[:,:,0]>0)
    lost = first_run(~both.any(1),3)
    one = first_run(~both.all(1),3)
    # Relative motion is in the rotating EE frame. A commanded opening is not evidence of accidental slip.
    local = rot(z["ee"][:,3:7]).inv().apply(z["plug_pose"][:,:3]-z["ee"][:,:3])
    relative = np.linalg.norm(local-local[0],axis=1)*1000
    opening = first_run(z["actual_opening_m"]-z["actual_opening_m"][0]>.005,3)
    slip = first_run((relative>=.010)&(~both.any(1))&
                     (np.arange(len(relative))<(opening if opening is not None else len(relative))),3)
    before = slice(0,near+1 if near is not None else len(relative))
    target = (z["goal_distance_m"]*1000)
    premature = lost is not None and (near is None or lost < near)
    recovered = near is not None and len(radial)>near+4 and first_run(radial[near:]<=tolerance,5) is not None
    if success:
        stage = "success"
    elif premature:
        stage = "D" if slip is not None and slip<=lost+6 else "C"
    elif near is None:
        if motion.max()<10 or (target[0]-target.min())<10:
            stage = "H"
        elif target.min()>60:
            stage = "B"
        else:
            stage = "E"
    elif radial[near]>tolerance:
        stage = "E"
    elif target.min()<15:
        stage = "G"
    else:
        stage = "F"
    flag = None
    if not success and near is not None and len(radial)-near>=20 and not recovered:
        flag = "F"
    idx = first_run(np.abs(z["raw_targets"][:,7])>1)
    severe = first_run(np.abs(z["raw_targets"][:,7])>1.1)
    presence = bool(trace["pair_report"]["actor_headers"] and not trace["pair_report"]["errors"])
    contact = bool(((z["pair_points"]>0)&(z["pair_impulse_Ns"]>1e-8)).any()) if presence else None
    state = dict(failure_stage=stage,additional_stage=flag if flag!=stage else None,
        first_divergence_s=at(drift),first_joint_difference_s=at(different),
        first_grip_clip_after_divergence=(idx>=drift if idx is not None and drift is not None else None),
        first_over_1_1_after_divergence=(severe>=drift if severe is not None and drift is not None else None),
        mesh_near_s=at(near),mesh_intersection_s=at(crossing),min_mesh_gap_mm=float(mesh.min()),
        physical_pair_contact=contact,min_goal_mm=float(target[closest]),min_goal_s=at(closest),
        radial_at_min_mm=float(radial[closest]),angle_at_min_deg=float(phi[closest]),
        radial_tolerance_mm=tolerance,axial_at_min_mm=float(axial[closest]),
        radial_at_3_s_mm=float(radial[60]) if len(radial)>60 else None,
        first_at_35mm_axial_s=at(by_axis),radial_at_35mm_axial_mm=None if by_axis is None else float(radial[by_axis]),
        radial_at_near_mm=None if near is None else float(radial[near]),
        angle_at_near_deg=None if near is None else float(phi[near]),
        radial_within_tolerance_after_near=bool(recovered) if near is not None else None,
        angle_after_1s_deg=None if near is None or near+20>=len(phi) else float(phi[near+20]),
        first_opening_s=at(opening),first_loss_one_or_more_s=at(one),first_loss_all_s=at(lost),
        relative_motion_before_near_mm=float(relative[before].max()),
        any_contact_held_to_near=bool(not premature) if near is not None else None,
        held_to_end=bool(both[-1].any()),early_slip_proxy=slip is not None,slip_proxy_s=at(slip))
    details = dict(official_final=goals[-1],divergence=event(z,drift),near=event(z,near),
          mesh_intersection=event(z,crossing),closest=event(z,closest),loss=event(z,lost),
          opening=event(z,opening),slip_proxy=event(z,slip))
    return state,details


def gripper_effects(m,z,trace):
    g = z["raw_targets"][:,7]
    action = trace["contract"]["gripper_action"]
    open_q,closed_q = np.asarray(action["open"]),np.asarray(action["closed"])
    linear = (np.clip(g[:,None],-1,1)+1)/2
    gap = np.max(np.abs(z["finger_processed"]-(closed_q+(open_q-closed_q)*linear)))
    require(gap<=3e-6,"finger decode mismatch")
    if m["mode"]!="expert":
        np.testing.assert_array_equal(z["predicted_chunks"][:,:4].reshape(-1,8)[:len(g)],z["raw_targets"])
    arm_delta = abs(z["arm_processed"]-z["applied_targets"][:,:7]).max()
    require(arm_delta<=3e-6,"arm transmission mismatch")
    i = int(np.argmax(abs(g)))
    s = dict(task=m["task"],scene_seed=m["scene_seed"],policy=m["mode"],run=m["run"],
             success=m["success"],end_reason=m["official_reason"],seconds=m["duration_s"],
             steps=m["steps"],first_clip_s=at(first_run(abs(g)>1)),first_over_1_1_s=at(first_run(abs(g)>1.1)),
             peak_gripper_s=at(i),peak_gripper_raw=float(g[i]),clips=int((abs(g)>1).sum()),
             max_arm_decode_rad=float(arm_delta),max_finger_decode_m=float(gap),
             max_step_command_rad=float(np.max(abs(np.diff(z["applied_targets"][:,:7],axis=0)))) if len(g)>1 else 0.,
             peak_joint_innovation_s=at(int(np.argmax(np.abs(z["raw_targets"][:,:7]-z["joints"][:-1,:7]).max(1)))),
             video=str(Path(m["source"])) if "video_qc" in m else None)
    return s


def load(folder):
    m = read(folder/"metrics.json")
    require(sha(folder/"trajectory.npz")==m["trajectory_sha256"],"changed trajectory")
    trace = read(Path(m["source"])/"trace.json")
    require(sha(Path(m["source"])/"trace.json")==m["trace_sha256"],"changed raw trace")
    with np.load(folder/"trajectory.npz") as d:
        z = dict(d)
    goals = read(Path(m["source"])/"goals.json")
    require(len(goals)==len(z["raw_targets"]) and m["success"]==bool(z["success"].any()),"score mismatch")
    return m,z,trace,goals

def overlay(folder,m,z,gap,near):
    """Additional 0.25x window around observed interaction, kept separate from closest approach."""
    file = folder/"mesh_approach_quarter.mp4"
    if not (Path(m["source"])/"rgb.zip").is_file():
        return None
    stamp = file.with_suffix(".json")
    if stamp.exists():
        prior = read(stamp)
        require(sha(file)==prior["video"]["sha256"] and prior["trajectory"]==m["trajectory_sha256"],
                "changed annotated clip")
        return prior
    index = near if near is not None else int(np.argmin(gap))
    begin,end = max(index-28,0),min(index+42,len(gap)-1)
    preview = []
    with zipfile.ZipFile(Path(m["source"])/"rgb.zip") as data,Movie(file,5) as movie:
        for i in range(begin,end+1):
            a = min(i,len(z["raw_targets"])-1)
            title = f'{TITLE[m["task"]]}  /  {LABEL[m["mode"]]}  /  Seed {m["scene_seed"]}  /  {i/20:.2f} s   step {i}   /   0.25x'
            info = f'Mesh gap {gap[i]:.2f} mm    Radial {z["radial_m"][i]*1000:.2f} mm    Axial {z["axial_m"][i]*1000:.2f} mm    Gripper {z["raw_targets"][a,7]:+.3f}'
            banner = lines(960,90,[(title,AQUA),(info,AMBER),("Observed geometry only    /    force at socket unavailable",GREY)],18)
            frame = np.vstack([banner,focus({k:rgb(data,k,i) for k in VIEWS if k!="agentview"})])
            movie.frame(frame)
            if i in (begin,index,end):
                preview.append(frame)
    save_preview(file.with_suffix(".jpg"),preview)
    qc = dict(start_step=begin,end_step=end,reference_step=index,trajectory=m["trajectory_sha256"],
              trigger="mesh within 0.2 mm" if near is not None else "minimum gap",video=verify(file,end-begin+1,5,90))
    write(stamp,qc)
    return qc


def analyze(root,task,scene,slow):
    base = root/task.replace("/","_")/f"seed_{scene}"
    paths = {arm:base/arm for arm in LABEL if (base/arm/"metrics.json").exists()}
    if not paths:
        return []
    reference = next(iter(paths))
    _,ref,first,_ = load(paths[reference])
    rows = []
    for arm,folder in paths.items():
        m,z,trace,goals = load(folder)
        require((task,scene,arm)==(m["task"],m["scene_seed"],m["mode"]),"incorrect archive index")
        check = reset_comparison(first,trace)
        identical = check["bitwise_states"] and not check["different_fields"]
        core = gripper_effects(m,z,trace)
        core.update(video=str(folder/"overview.mp4") if "video_qc" in m else None,
                    reset_reference=reference,identical_reset_and_contract=identical,trace=m["trace_sha256"])
        if task in RECOG:
            metrics,detail = recog(z,trace,goals)
        else:
            other = root/"mesh_separation"/folder.relative_to(root)
            proof = read(other/"mesh.json")
            require(proof["trajectory"]==m["trajectory_sha256"] and
                    sha(other/"mesh.npz")==proof["sha256"],"incorrect mesh record")
            with np.load(other/"mesh.npz") as mesh:
                np.testing.assert_array_equal(mesh["time"],z["time"])
                gap = mesh["gap_mm"]
            metrics,detail = insertion(z,trace,goals,gap,ref if reference=="expert" else None,identical)
            if slow:
                detail["slow_clip"] = overlay(folder,m,z,gap,first_run(gap<=.2))
        core.update(metrics)
        rows.append(dict(sample=core,comparison=check,detail=detail,first_clip=m["first_out_of_range"],
                       peak_gripper=m["peak_gripper"],first_over_1_1=m["first_over_1_1"],historical=m.get("historical")))
    return rows


def summarize(rows,recog_mode):
    fields = (["success","effective_gel_contact","target_gel_contact","correct_choice","wrong_choice","grasp",
        "target_grasp","released_at_goal","stable_correct_placement","different_cap_after_contact"] if recog_mode else
        ["success","any_contact_held_to_near","held_to_end","early_slip_proxy","physical_pair_contact"])
    aggs = {}
    for task in sorted({r["task"] for r in rows}):
        aggs[task] = {}
        for arm in LABEL:
            group = [r for r in rows if r["policy"]==arm and r["task"]==task]
            if not group:
                continue
            result = dict(trials=len(group),stages=dict(Counter(r["failure_stage"] for r in group)))
            result.update({k:dict(count=sum(bool(r[k]) for r in group),n=sum(r[k] is not None for r in group))
                           for k in fields})
            for k in (("contact_events","distinct_caps_touched","contacts_before_lift","contact_to_selection_s",
                       "first_contact_s","first_selection_s","local_turn_deg") if recog_mode else
                      ("mesh_near_s","radial_at_near_mm","min_goal_mm","first_divergence_s","peak_gripper_s")):
                vals = [r[k] for r in group if r[k] is not None]
                result[k] = dict(n=len(vals),median=float(np.median(vals)) if vals else None,
                                 mean=float(np.mean(vals)) if vals else None)
            aggs[task][arm] = result
    return aggs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite",choices=("recog","insertion"))
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--slow",action="store_true")
    a = p.parse_args()
    recog_mode = a.suite=="recog"
    tasks = RECOG if recog_mode else INSERTION
    evidence = [r for t in tasks for seed in SEEDS for r in analyze(a.root,t,seed,a.slow)]
    rows = [r["sample"] for r in evidence]
    if not a.partial:
        if recog_mode:
            expected = {(t,k,s) for t in tasks for k in ORDER[1:] for s in SEEDS}
        else:
            expected = {(t,k,9000) for t in tasks for k in ORDER}
        require(expected.issubset({(r["task"],r["policy"],r["scene_seed"]) for r in rows}),"incomplete records")
    require(bool(rows),"no evidence")
    for r in rows:
        print(r["task"],r["scene_seed"],r["policy"],r["failure_stage"],r.get("first_divergence_s"),
              r.get("mesh_near_s"),r.get("selected"),r["identical_reset_and_contract"],flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    table(a.out/(a.suite+"_diagnostics.csv"),rows)
    write(a.out/(a.suite+"_diagnostics.json"),dict(summary=summarize(rows,recog_mode),evidence=evidence,
           scope="Only actual recorded state sequences. Diagnostic repeats never replace historical scores.",
           deviation="root difference >=10 mm vs synchronized expert, 5 successive states from first policy command",
           joint_difference="max applied joint difference >50 mrad for 5 successive commands",
           pair_contact="solver-only. Null for missing callbacks. Unsigned mesh gap is an independent proxy.",
           contact="positive filtered cap gel load for 5 consecutive 100 Hz ticks, gaps <100 ms merged per cap",
           direction="angle between EE displacements 250 ms before and after contact, both >=5 mm",
           choice="first cap lifted 15 mm for 3 control samples with filtered gel or housing load, EE within 60 mm",
           correct_placement="official target in receptacle with release and stability. Intermediate release also kept.",
           grasp="insertion begins already held. Slip proxy requires 10 mm relative motion plus 3 samples without contact before opening.",
           intervention="none. All selection and outcome fields are post-hoc descriptive observations."))


if __name__=="__main__":
    main()
