"""P0 short takeovers and native command rollouts. Only official success counts as task success."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np

from casr_movie import read,write,sha,require
from collect_openvitac_native import protocol
from openvitac_transfer import result_metrics
from tacmind_rollout import MODES


def table(path,rows):
    require(rows and all(set(r)==set(rows[0]) for r in rows),"inconsistent columns")
    with path.open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classify(d,threshold=10.):
    return int(d>threshold)-int(d< -threshold)


def extended(cohort,r):
    from casr_crossed_data import windows
    from train_casr_crossed import direction
    g,l,m = (r[k] for k in ("group","layout","mass"))
    file = cohort/"takeover"/g/f'l{l}_m{m}_{r["arm"]}'/"trace.npz"
    require(sha(file)==r["trace_sha256"],"wrong physical trace")
    def expert(layout):
        with np.load(cohort/"expert"/g/f"l{layout}_m{m}.npz") as z:
            return windows(z["state"],z["target"],z["touch"])[1][0]
    with np.load(file) as z:
        hand,obj = z["ee"],z["objects"]
        score = float(direction(z["chunks"][0],expert(l),expert(1-l)))
        goal = z["goal"]
        sign = int(np.sign(goal[1]-obj[0,1]))
        q = z["states"][:,7]*1000
    grip_dt = np.linalg.norm((obj-hand)-(obj-hand)[0],axis=1)*1000
    dist = np.linalg.norm(goal[:2]-obj[:,:2],axis=1)*1000
    full = result_metrics(obj,hand,goal)
    z0,ze = full["start_object_z_mm"],full["end_object_z_mm"]
    delta = r["signed_object_y_mm"]
    actual = classify(delta)
    require(np.isclose(dist[0]-dist[-1],r["distance_reduction_mm"],atol=.0001),"distance correction")
    return dict(**r,expert_command_projection=score,predicted_direction_correct=int(score>0),
                goal_world_y_sign=sign,measured_direction_class=actual,direction_correct=int(actual==1),
                no_effective_motion=int(actual==0),lost_height=int(not r["retained"]),
                z_start_mm=z0,z_end_mm=ze,z_change_mm=ze-z0,max_hand_object_relative_drift_mm=float(grip_dt.max()),
                finger_min_mm=float(q.min()),finger_max_mm=float(q.max()),
                initial_target_xy_mm=float(dist[0]),final_target_xy_mm=float(dist[-1]),
                physical_flip_vs_query=None,full_task_success=None,source=str(file))


def m03(cohort,out):
    from report_casr_takeover import paired,report
    from takeover_casr import ARMS
    original = report(cohort,False)
    require(original==read(cohort/"m03_full_1222.json") and original["episodes"]==288,"different source")
    rows = [extended(cohort,r) for r in original["traces"]]
    key = lambda r:(r["group"],r["layout"],r["mass"])
    native = {key(r):r["measured_direction_class"] for r in rows if r["arm"]=="query"}
    for r in rows:
        if r["arm"].startswith("query_"):
            r["physical_flip_vs_query"] = int(native[key(r)]*r["measured_direction_class"]==-1)
    fields = ("predicted_direction_correct","direction_correct","no_effective_motion","first_prefix_mm",
              "signed_object_y_mm","distance_reduction_mm","retained","lost_height","z_start_mm","z_end_mm",
              "z_change_mm","max_hand_object_relative_drift_mm","initial_target_xy_mm","final_target_xy_mm")
    agg = {}
    groups = {}
    cells = []
    for arm in ARMS:
        sub = [r for r in rows if r["arm"]==arm]
        require(len(sub)==48 and {key(r) for r in sub}==set(native),"unmatched cases")
        values = {k:np.array([r[k] for r in sub],dtype="d").reshape(12,2,2) for k in fields}
        groups[arm] = values
        summary = agg[arm] = dict(n=len(sub),mean={k:float(v.mean()) for k,v in values.items()},
            correct=sum(r["direction_correct"] for r in sub),
            predicted_correct=sum(r["predicted_direction_correct"] for r in sub),
            no_motion=sum(r["no_effective_motion"] for r in sub),
            retained=sum(r["retained"] for r in sub),
            min_abs_motion_mm=min(abs(r["signed_object_y_mm"]) for r in sub),
            max_relative_drift_mm=max(r["max_hand_object_relative_drift_mm"] for r in sub),
            max_finger_mm=max(r["finger_max_mm"] for r in sub))
        if arm.startswith("query_"):
            summary["flips"] = sum(r["physical_flip_vs_query"] for r in sub)
        print(arm,summary["predicted_correct"],summary["correct"],summary["mean"]["signed_object_y_mm"],
              summary.get("flips"),flush=True)
        for i,g in enumerate(original["groups"]):
            cells.append(dict(group=g,arm=arm,**{k:float(v[i].mean()) for k,v in values.items()},
                        flip_count=sum(r["physical_flip_vs_query"] for r in sub if r["group"]==g)
                        if arm.startswith("query_") else None))
    qp = {k:paired(groups["query"][k],groups["parallel"][k]) for k in fields}
    np.testing.assert_allclose(qp["signed_object_y_mm"]["interval"],
                    original["contrasts"]["query minus parallel"]["signed_object_y_mm"]["interval"])
    summary = dict(n=288,geometries=12,seed=0,draw=0,summary=agg,query_minus_parallel=qp,
             bootstrap="10000 paired resamples of 12 geometries, averaging all 4 mass/layout cells per geometry",
             duration_s=.8,predicted_direction="first 16 targets projected onto paired expert commands at takeover",
             measured="signed y displacement toward actual goal, >10 mm correct, within +/-10 mm no effective motion",
             distance="horizontal distance to plate centre, initial minus final in mm",
             retained="object z >= 20 mm throughout, height proxy. Hand-relative drift also reported.",
             lost_height="failure of retention proxy, detects drops, cannot measure all finger slip",
             selection="all geometries including the failed visibility check",full_task_success=None,
             source_sha256=original["source_sha256"],checkpoints=original["manifest"]["weights"])
    out.mkdir(exist_ok=True,parents=True)
    table(out/"m03_physical_results.csv",rows)
    table(out/"m03_geometry_pairs.csv",cells)
    write(out/"m03_summary.json",summary)


def first_run(mask,minimum=1):
    x = np.asarray(mask,dtype=bool)
    require(x.ndim==1 and minimum>0,"invalid event mask")
    jumps = np.diff(np.r_[0,x,0])
    starts,ends = np.flatnonzero(jumps==1),np.flatnonzero(jumps==-1)
    eligible = starts[ends-starts>=minimum]
    return int(eligible[0]) if len(eligible) else None


def event_time(tick):
    return None if tick is None else round(tick/120,6)


def native_events(d,m):
    """Use measured object and actual gel vertices. Counters can be nonzero at rest."""
    xyz,quat = d["xyz"],d["quat"]
    goal,wrong = (np.asarray(m[k]) for k in ("goal","other_goal"))
    ticks = np.arange(len(xyz))
    require(len(xyz)==m["n"]+1 and np.array_equal(d["tick"],ticks),"missing ticks")
    require(d["pad_valid"].all() and not d["stale"].any(),"invalid tactile stream")
    both = (d["contact_vertices"]>0).all(1)
    close = first_run(both,6)
    up = first_run((xyz[:,2]>=.020)&both,6)
    def above(g):
        return (abs(xyz[:,:2]-g[:2])<.040).all(1)
    def seated(g):
        return above(g)&(abs(xyz[:,2]-(g[2]+.0075))<.01)&(1-2*(quat[:,:2]**2).sum(1)>.965)
    # First actual transfer into either footprint while holding the object, at height.
    moving = both&(xyz[:,2]>=.020)
    correct = first_run(above(goal)&moving,6)
    incorrect = first_run(above(wrong)&moving,6)
    choice = min([x for x in (correct,incorrect) if x is not None],default=None)
    # A drop is distinguished from release on a plate. Separate never-lifted cases.
    airborne = ticks>(up if up is not None else len(ticks))
    bilateral_loss = first_run(airborne&~both,6)
    release = first_run(airborne&~(d["contact_vertices"]>0).any(1),6)
    if up is not None:
        carried = choice is not None and choice>=up and (bilateral_loss is None or bilateral_loss>=choice)
        slip = release is not None and not (above(goal)[release] or above(wrong)[release])
    else:
        carried,slip = False,None
    # Read back from franka_panda_gsmini.usda using read_tool_geometry(ee_link="panda_hand").
    # Parallel sliding fingers, one metre pad travel per metre of command. No score overrides.
    released = d["state"][:,7] >= .039-.010-1e-12
    gate = float(goal[2]+.0075+.055+.118181646+.050-.010)
    retracted = d["ee"][:,2] >= gate
    ready = seated(goal)&released
    max_h = float(d["ee"][ready,2].max()) if ready.any() else None
    reconstructed = first_run(ready&retracted)
    correct_place = bool(ready[-1])
    wrong_place = bool(seated(wrong)[-1] and released[-1])
    if m["success"]:
        require(correct_place,"official success and final measured state disagree")
        stage = "success"
    elif up is None:
        stage = "no_sustained_bilateral_contact" if close is None else "no_sustained_lift"
    elif slip:
        stage = "lost_contact_outside_plate"
    elif choice is None:
        stage = "no_transfer_to_plate"
    elif choice==incorrect:
        stage = "wrong_plate_first"
    elif ready.any() and not correct_place:
        stage = "placement_not_maintained"
    elif ready.any() and reconstructed is None:
        stage = "retract_gate"
    elif not correct_place:
        stage = "placement_or_release"
    else:
        stage = "final_official_gate"
    return dict(task=m["task"] if "task" in m else "weight_classification",
                seed=m["seed"],policy=m["arm"],label=m["label"],goal=m["target_plate"],
                success=bool(m["success"]),timeout=bool(m["truncated"]),failure_stage=stage,
                grasp=close is not None,lift=up is not None,retention=carried,
                correct_classification=choice is not None and choice==correct,
                wrong_classification=choice is not None and choice==incorrect,classified=choice is not None,
                correct_placement=correct_place,wrong_placement=wrong_place,drop_proxy=slip,
                ever_seated=bool(seated(goal).any()),ever_placed=bool(ready.any()),
                placed_and_released_duration_s=float(ready.sum()/120),
                first_seated_s=event_time(first_run(seated(goal))),
                first_correct_placement_s=event_time(first_run(ready)),
                required_ee_z_mm=gate*1000,peak_ee_z_while_placed_mm=None if max_h is None else max_h*1000,
                retract_shortfall_mm=None if max_h is None else (gate-max_h)*1000,
                score_reproduced=(reconstructed is not None)==bool(m["success"]) and
                    (reconstructed is None or reconstructed==m["n"]),
                first_grasp_s=event_time(close),lift_s=event_time(up),choice_s=event_time(choice),
                loss_of_bilateral_s=event_time(bilateral_loss),loss_of_both_pads_s=event_time(release),
                simulation_s=event_time(m["n"]),max_z_mm=float(xyz[:,2].max()*1000),
                standby_y_mm=float(1000*d["other_xyz"][0,1]),min_pad_lag=int((ticks-d["pad_step"]).min()),
                max_pad_lag=int((ticks-d["pad_step"]).max()))


def weight(source,main,out,task,run,fm,pi,rgb=None):
    from report_openvitac_native import online
    pi_modes = ["pi05"]
    rows = []
    init = {}
    extra=("act","diffusion") if rgb else ()
    for group,p in [(fm,False),(pi,True)]+([(rgb,False)] if rgb else []):
        result = online(source,task,group,run,p)
        base = source/run/task/group
        for mode,entries in result["episodes"].items():
            require(mode in (pi_modes if p else extra if group==rgb else MODES),"unregistered arm")
            for r in entries:
                tag = f'{r["seed"]}_{mode}'
                raw = base/"physical"/tag
                data = read(raw.with_suffix(".json"))
                require(sha(raw.with_suffix(".json"))==r["physical_sha256"] and data["arm"]==mode
                        and data["seed"]==r["seed"] and data["success"]==r["success"] and
                        data["n"]==r["ticks"] and data["trace_sha256"]==sha(raw.with_suffix(".npz")) and
                        data["frames_sha256"]==sha(raw.with_suffix(".zip")),"mismatched record")
                with np.load(raw.with_suffix(".npz")) as z,np.load(base/(tag+".npz")) as a:
                    for orig,check in (("sent","actual"),("state","observed"),("ee","ee")):
                        np.testing.assert_array_equal(z[orig],a[check])
                    state = np.r_[z["state"][0],z["xyz"][0],z["quat"][0],z["other_xyz"][0],
                                  z["ee"][0],data["goal"]]
                    np.testing.assert_allclose(state,init.setdefault(r["seed"],state),rtol=0,atol=1e-6)
                    item = native_events(z,data)
                    item.update(task=task,raw=str(raw),ticks=r["ticks"],replans=r["replans"],
                            checkpoint=r["weights"],result=sha(base/(tag+".json")),issue_ticks=r["measured_difference_ticks"],
                            clipped_finger_commands=r["raw_gripper_clips"],median_ipc_ms=float(np.median(a["ms"])),
                            p95_ipc_ms=float(np.percentile(a["ms"],95)),wall_s=r["elapsed_seconds"])
                rows.append(item)
    expert = main/"expert/expert"
    meta = read(expert.with_suffix(".json"))
    with np.load(expert.with_suffix(".npz")) as z:
        np.testing.assert_allclose(np.r_[z["state"][0],z["xyz"][0],z["quat"][0],z["other_xyz"][0],
                                  z["ee"][0],meta["goal"]],init[meta["seed"]],rtol=0,atol=1e-6)
        ref = native_events(z,meta)
    fields = ("success","grasp","lift","retention","correct_classification","classified",
              "correct_placement","ever_placed","score_reproduced","wrong_classification","wrong_placement","drop_proxy")
    stats = {}
    for mode in (*MODES,"pi05",*extra):
        group = [r for r in rows if r["policy"]==mode]
        require([r["seed"] for r in group]==protocol(task)["control_scenes"],"incomplete rollout")
        stats[mode] = {key:dict(count=sum(bool(r[key]) for r in group),n=sum(r[key] is not None for r in group))
                       for key in fields}
        stats[mode]["retention_given_lift"] = dict(count=stats[mode]["retention"]["count"],
                                      n=stats[mode]["lift"]["count"])
        print(mode,[(key,x["count"],x["n"]) for key,x in stats[mode].items()],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    table(out/"physical_results.csv",rows)
    write(out/"physical_summary.json",dict(task=task,scene_count=4,train_seed=0,summary=stats,expert=ref,
         init_atol=1e-6,grasp="both gel pads with positive contact vertex count for 6 ticks (50 ms)",
         lift="sustained bilateral contact with object origin at least 20 mm high for 50 ms",
         classification="first plate footprint entered for 50 ms during a bilateral lift; no decision counts as failure",
         retention="bilateral lift carried to either footprint without 50 ms loss of either pad",
         drop_proxy="both pads lose all contact for 50 ms outside both footprints, conditional on lift",
         placement="inside correct footprint, height and upright limits at termination and measured release gate",
         success="unchanged native task including release and retract",
         caveat="two physical configurations repeated twice, unused block position encodes class"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case",choices=("m03","weight","hardness"))
    p.add_argument("--ov",type=Path,default=Path("runs/openvitac_20261215"))
    p.add_argument("--main",type=Path,default=Path("runs/casr_main_experiments"))
    p.add_argument("--cohort",default="challenge_1222b")
    p.add_argument("--out",type=Path)
    p.add_argument("--run",default="control01")
    p.add_argument("--fm",default="stage01")
    p.add_argument("--pi",default="ovpi01")
    p.add_argument("--rgb")
    a = p.parse_args()
    if a.case=="m03":
        m03(a.ov/"crossed"/a.cohort,a.out or a.main/"reports")
    else:
        path = a.main/("openvitac_"+a.case)
        weight(a.ov/"native01",path,a.out or path,a.case+"_classification",a.run,a.fm,a.pi,a.rgb)


if __name__=="__main__":
    main()
