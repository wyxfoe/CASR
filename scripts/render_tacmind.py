"""Derive synchronized H.264 views and numerically check recorded TacMind boundaries."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from casr_movie import (Movie,lines,tile,fit,read,write,require,sha,verify,save_preview,
                        AMBER,AQUA,BG,GREEN,GREY,RED,TEXT)

LABEL = dict(expert="Expert",vision="FM-DiT Vision",parallel="FM-DiT Parallel",query="CASR Query",
             hybrid="CASR Hybrid",act_tactile="ACT Tactile",pi05="π0.5")
TITLE = {"precision/04":"Precision 04","dynamic/00":"Dynamic 00","recog/03":"Recog 03","recog/07":"Recog 07"}
ORDER = tuple(LABEL)
LABEL.update(act="ACT",diffusion="Diffusion Policy")
VIEWS = ["external","agentview","wristview","gsmini_left","gsmini_right"]
BASE = Path("runs/bench_dev_20261221")
ROOT = Path("runs/isaac_visual_diagnosis")


def rot(q):
    return Rotation.from_quat(np.roll(np.asarray(q),-1,axis=-1))


def errors(task,goal,z):
    """Root displacement from the authored desired pose, distinct from socket origin distance."""
    plug,socket = z["objects"][:,0],z["destination"]
    dynamic = task=="dynamic/00"
    offset = goal["goal_offset_in_fixture_m" if dynamic else "target_local_offset"]
    expected = goal["expected_object_local_quat_wxyz" if dynamic else "expected_object_local_quat"]
    tf = rot(socket[:,3:7])
    desired = socket[:,:3]+tf.apply(offset)
    goal_rotation = tf*rot(expected)
    error = plug[:,:3]-desired
    if dynamic:
        a = np.asarray(goal["bore_axis_local"],dtype=float)
        axis = tf.apply(a/np.linalg.norm(a))
    else:
        axis = np.array([0.,0.,1.])
    axial = np.sum(error*axis,axis=1)
    radial = np.linalg.norm(error-axial[:,None]*axis,axis=1)
    angle = (goal_rotation.inv()*rot(plug[:,3:7])).magnitude()
    axis_dot = np.sum(goal_rotation.apply([0.,0.,1.])*rot(plug[:,3:7]).apply([0.,0.,1.]),axis=1)
    return dict(plug_pose=plug[:,:7],socket_pose=socket[:,:7],
                goal_pose=np.c_[desired,np.roll(goal_rotation.as_quat(),1,axis=1)],
                goal_delta_m=error,goal_distance_m=np.linalg.norm(error,axis=1),
                radial_m=radial,axial_m=axial,orientation_rad=angle,axis_alignment=axis_dot,
                root_distance_m=np.linalg.norm(plug[:,:3]-socket[:,:3],axis=1),
                hand_gap_m=np.linalg.norm(plug[:,:3]-z["ee"][:,:3],axis=1))


def first(flags):
    ii = np.flatnonzero(flags)
    return int(ii[0]) if len(ii) else None


def grip_event(z,i):
    if i is None:
        return None
    info = dict(action_step=i+1,start_s=i/20,pre_joints=z["joints"][i],ee=z["ee"][i],
                predicted=z["raw_targets"][i],applied=z["applied_targets"][i],
                gripper_raw=float(z["raw_targets"][i,7]),opening_mm=1000*z["actual_opening_m"][i],
                object_pose=z["objects"][i,0,:7],destination=z["destination"][i,:7],
                gel_N=z["gel_peak_N"][i],case_N=z["case_peak_N"][i])
    if "goal_distance_m" in z:
        info.update(distance_mm=z["goal_distance_m"][i]*1000,angle_deg=np.degrees(z["orientation_rad"][i]))
    return info


def summarize(trace,z,goals):
    n = len(z["raw_targets"])
    task = trace["task"]
    require(len(goals)==trace["steps"]==n and len(z["joints"])==n+1 and trace["dt"]==.05,"incomplete trace")
    np.testing.assert_allclose(np.diff(z["time"]),.05,atol=1e-7)
    np.testing.assert_array_equal(np.diff(z["sim_step"]),1)
    np.testing.assert_allclose(z["arm_processed"],z["applied_targets"][:,:7],atol=3e-6,rtol=0)
    np.testing.assert_allclose(z["applied_targets"][:,7],np.clip(z["raw_targets"][:,7],-1,1))
    np.testing.assert_array_equal(z["success"],[bool(x["success"]) for x in goals])
    for kind in ("gel","case"):
        z[kind+"_peak_N"] = np.linalg.norm(z[kind+"_force_w"],axis=-1).max(1)
    if trace["mode"]!="expert":
        c = z["predicted_chunks"]
        reply = 4 if trace["mode"] in ("act","diffusion") else 16
        require(c.shape==((n+3)//4,reply,8),"replans")
        np.testing.assert_array_equal(c[:,:4].reshape(-1,8)[:n],z["raw_targets"])
    success_i = first(z["success"])
    # A native expert keeps placing, opening and retreating after it first passes
    # the evaluator. Preserve that entire official recording, including release.
    last = n
    success = success_i is not None
    status = "Success" if success else "Timeout" if not trace["terms"] or all(
        "time" in t for t in trace["terms"]) else "Terminated"
    a = np.abs(z["raw_targets"][:,7])
    grip = a>1
    g = dict(task=task,mode=trace["mode"],scene_seed=trace["scene_seed"],steps=n,last_displayed_step=last,
             first_official_success=None if success_i is None else success_i+1,
             duration_s=last/20,success=success,status=status,terminal_terms=trace["terms"],
             last_official_goal=goals[-1],scoring=trace["score"],gripper_out_of_range=int(grip.sum()),
             first_out_of_range=grip_event(z,first(grip)),peak_gripper=grip_event(z,int(np.argmax(a))),
             first_over_1_1=grip_event(z,first(a>1.1)),pair_report=trace.get("pair_report"))
    if not task.startswith("recog"):
        z.update(errors(task,trace["score"]["goal"],z))
        if task=="dynamic/00":
            for k,q in enumerate(goals,1):
                if "radial_error_m" in q:
                    # Official float32 rotations/projections vs SciPy float64. A dropped
                    # plug can fall metres. Scale the rounding budget with displacement.
                    tol = 2e-6 + 8*np.finfo(np.float32).eps*z["goal_distance_m"][k]
                    np.testing.assert_allclose(z["radial_m"][k],q["radial_error_m"],atol=tol,rtol=0.)
                    np.testing.assert_allclose(z["axial_m"][k],q["axial_error_m"],atol=tol,rtol=0.)
        for key,idx in [("first_out_of_range",first(grip)),("peak_gripper",int(np.argmax(a))),
                        ("first_over_1_1",first(a>1.1))]:
            g[key] = grip_event(z,idx)
        mini = int(np.argmin(z["goal_distance_m"][:last+1]))
        reports = g["pair_report"]
        valid = bool(reports and reports["actor_headers"] and not reports["errors"])
        hit = first((z["pair_points"]>0)&(z["pair_impulse_Ns"]>1e-8)&(np.arange(n+1)>0))
        g.update(min_distance_mm=1000*z["goal_distance_m"][mini],min_step=mini,
                 min_radial_mm=1000*z["radial_m"][:last+1].min(),
                 angle_at_min_deg=np.degrees(z["orientation_rad"][mini]),
                 first_contact_step=hit,physical_pair_contact=bool(hit is not None) if valid else None,
                 contact_point_steps=int((z["pair_points"][1:]>0).sum()),
                 first_contact_point_step=first((z["pair_points"]>0)&(np.arange(n+1)>0)),
                 peak_pair_impulse_Ns=float(z["pair_impulse_Ns"][1:].max()),
                 peak_pair_step=int(z["pair_impulse_Ns"][1:].argmax())+1)
        g["focus_step"] = hit if hit is not None else mini
        g["focus_reason"] = "Plug / socket contact" if hit is not None else "Closest approach"
    else:
        hit = first((z["gel_peak_N"].max(axis=(1,2))>.05))
        g["focus_step"] = hit if hit is not None else last//2
        g["focus_reason"] = "First pad load" if hit is not None else "Midpoint"
    return g


def reset_comparison(reference,other):
    diff = {}
    for stage in ("reset","initial"):
        values = {}
        for k,x in reference[stage].items():
            a,b = np.array(x),np.array(other[stage][k])
            if k in ("objects","destination","robot_base","ee"):
                values[k+"_xyz_m"] = float(np.linalg.norm(a[...,:3]-b[...,:3],axis=-1).max())
                values[k+"_angle_rad"] = float(np.max((rot(a[...,3:7]).inv()*rot(b[...,3:7])).magnitude()))
                if a.shape[-1]>7:
                    values[k+"_velocity_max"] = float(np.abs(a[...,7:]-b[...,7:]).max())
            else:
                values[k+"_max_abs"] = float(np.abs(a-b).max())
        diff[stage] = values
    fields = ("task","scene_seed","decimation","dt","physics_dt","score","contract","external_camera",
              "joint_names","arm_limits","object_names","filters","platform_mount","initial_fixture_velocity_y")
    diff["different_fields"] = [k for k in fields if reference.get(k)!=other.get(k)]
    diff["bitwise_states"] = all(reference[k]==other[k] for k in ("initial","reset"))
    return diff


def header(m,i,view,w,slow=False):
    status = m["status"] if i>=m["last_displayed_step"] else "Running"
    if m.get("first_official_success") is not None and i>=m["first_official_success"]:
        status = "Success" if i==m["last_displayed_step"] else "Success reached"
    color = dict(Success=GREEN,Timeout=AMBER,Terminated=RED).get(status,AQUA)
    line1 = f'{TITLE[m["task"]]}    /    {LABEL[m["mode"]]}     ·     {view}'
    line2 = f'Seed {m["scene_seed"]}    {i/20:05.2f} s    Step {i:03}    {status}'+("   0.25×" if slow else "")
    return lines(w,64,[line1,(line2,color)],19 if w>=720 else 15)


def rgb(archive,key,i):
    ext = "png" if key.startswith("gsmini") else "jpg"
    frame = cv2.imdecode(np.frombuffer(archive.read(f"{key}/{i:05}.{ext}"),np.uint8),cv2.IMREAD_COLOR)
    require(frame is not None and frame.max()>4,"missing or black RGB")
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)


def tactile(v,w=640,h=300):
    return np.hstack([tile(v[k],w//2,h,t,GREY) for k,t in zip(VIEWS[-2:],("Left tactile","Right tactile"))])


def focus(v,w=960):
    left = fit(v["external"],w*2//3,w//2)
    right = np.vstack([fit(v["wristview"],w//3,w//3),tactile(v,w//3,w//6)])
    return np.hstack([left,right])


def anchor(m,i,views):
    return np.vstack([header(m,i,"External   /   Wrist   /   Tactile",960),focus(views)])


def save_movies(source,folder,m):
    n = m["last_displayed_step"]
    names = ["external","agentview","wristview","tactile","overview","contact_quarter"]
    clip = max(0,m["focus_step"]-25),min(n,m["focus_step"]+35)
    m["slow_window_steps"] = clip
    samples = []
    with zipfile.ZipFile(source/"rgb.zip") as store, ExitStack() as stack:
        writers = {k:stack.enter_context(Movie(folder/(k+".mp4"),fps=5 if k=="contact_quarter" else 20))
                   for k in names}
        for i in range(n+1):
            v = {k:rgb(store,k,i) for k in VIEWS}
            for key,label in zip(VIEWS[:3],["External","Agent","Wrist"]):
                x = v[key]
                writers[key].frame(np.vstack([header(m,i,label,x.shape[1]),x]))
            writers["tactile"].frame(np.vstack([header(m,i,"GSmini",640),tactile(v)]))
            x = np.hstack([v["external"],np.vstack([fit(v["agentview"],360,360),fit(v["wristview"],360,360)])])
            writers["overview"].frame(np.vstack([header(m,i,"External   /   Agent   /   Wrist",1320),x]))
            if clip[0]<=i<=clip[1]:
                writers["contact_quarter"].frame(np.vstack([header(m,i,m["focus_reason"],960,True),focus(v)]))
            if i in (0,n//2,n,m["focus_step"]):
                samples.append(np.hstack([anchor(m,i,v),fit(v["agentview"],390,544)]))
    save_preview(folder/"review.jpg",samples)
    m["video_qc"] = {}
    for k,w in writers.items():
        m["video_qc"][k] = verify(w.path,w.n,w.fps,64)

def source_of(m):
    return Path(m["source"])


def target(task,seed):
    return ROOT/task.replace("/","_")/f"seed_{seed}"


def publish(run):
    base = BASE/"l20"/run
    stamp = read(base/"complete.json")
    found = sorted(base.glob("*/*/*/scene_*/trace.json"))
    require(len(found)==stamp["episodes"],f"missing traces {len(found)}/{stamp['episodes']}")
    for fp in found:
        src = fp.parent
        trace = read(fp)
        task,mode,seed = (trace[k] for k in ("task","mode","scene_seed"))
        folder = target(task,seed)/mode
        if (folder/"metrics.json").exists():
            prev = read(folder/"metrics.json")
            require(prev["trace_sha256"]==sha(fp),f"new recording cannot overwrite {folder}")
            continue
        require(all(sha(src/f)==v for f,v in trace["files"].items()),f"bad transfer {src}")
        with np.load(src/"trajectory.npz") as f:
            z = dict(f)
        goals = read(src/"goals.json")
        m = summarize(trace,z,goals)
        if mode!="expert":
            result = read(src.parent/"results.json")
            entry = next(e for e in result["episodes"] if e["seed"]==seed)
            require(entry["success"]==m["success"] and entry["steps"]==m["steps"]
                    and entry["goal_status"]==goals[-1] and result["success_contract"]==trace["score"]
                    and entry["status"]=="completed" and result["train_seed"]==0,"different official result")
            m.update(checkpoint=result["checkpoint_sha256"],official_reason=entry["reason"],
                     status="Success" if entry["success"] else "Terminated" if entry["terminated"] else "Timeout",
                     inference_rng="ACT deterministic" if mode in ("act_tactile","act") else
                         "native per-replan seed (0,task,scene,pre-action step)",
                     scene_rng=seed)
            xp = src.parent/f"seed{seed:05d}_clipped_actions.npz"
            if xp.exists():
                with np.load(xp) as q:
                    ij = q["steps"]-1
                    for key in ("raw_targets","applied_targets"):
                        np.testing.assert_array_equal(z[key][ij],q[key])
            if not task.startswith("recog") and mode not in ("pi05","act","diffusion"):
                old = BASE/"l20"/(("act" if mode=="act_tactile" else "d05")+task.split("/")[0]+"01")/task/mode
                archived = read(old/"results.json")
                require(archived["checkpoint_sha256"]==m["checkpoint"] and
                        archived["success_contract"]==trace["score"],"not a replay of the same policy")
                e = next(r for r in archived["episodes"] if r["seed"]==seed)
                m["historical"] = dict(steps=e["steps"],success=e["success"],reason=e["reason"],
                                        raw_clip_rows=e["action_clipping"]["clipped_steps"])
                if (old/xp.name).exists():
                    with np.load(old/xp.name) as q:
                        mask = q["steps"]<=m["steps"]
                        a = q["raw_targets"][mask]
                        b = z["raw_targets"][q["steps"][mask]-1]
                        if len(a):
                            diff = abs(a-b)
                            m["historical"].update(checked=len(a),max_arm_change_rad=diff[:,:7].max(),
                                max_gripper_change=diff[:,7].max(),same_raw_rows=bool(np.array_equal(a,b)))
        else:
            m.update(inference_rng="official online planner seed",scene_rng=seed,checkpoint=None,
                     official_reason="expert completed" if m["success"] else "expert ended")
        m.update(source=str(src),trace_sha256=sha(fp),run=run,initial=trace["initial"],
                 reset=trace["reset"],alignment=trace["alignment"],contact_filters=trace["filters"])
        require(not folder.exists(),f"existing partial output {folder}")
        import tempfile
        folder.parent.mkdir(exist_ok=True,parents=True)
        pending = Path(tempfile.mkdtemp(prefix="."+mode+"_",dir=folder.parent))
        if (src/"rgb.zip").is_file():
            save_movies(src,pending,m)
        with (pending/"trajectory.npz").open("xb") as f:
            np.savez_compressed(f,**z,official_goal_json=np.asarray([json.dumps(g) for g in goals]),
                    terminal_reason=np.asarray([""]*(len(goals)-1)+[m["official_reason"]]))
        m["trajectory_sha256"] = sha(pending/"trajectory.npz")
        write(pending/"metrics.json",m)
        pending.rename(folder)
        print("PUBLISHED",folder,m["status"],m["last_displayed_step"],m.get("first_contact_step"),
              m.get("min_distance_mm"),m["peak_gripper"]["gripper_raw"],flush=True)


def comparison(task,seed,version=""):
    path = target(task,seed)
    layout = ORDER[1:]+("act","diffusion") if version=="_eight" else ORDER
    meta = {k:read(path/k/"metrics.json") for k in layout if (path/k/"metrics.json").exists()}
    if version=="_eight":
        require(len(meta)==8, "incomplete eight-policy comparison")
    require(len(meta)>1 and all("video_qc" in m for m in meta.values()),"no shared views")
    raw = {k:read(source_of(m)/"trace.json") for k,m in meta.items()}
    ref = raw[next(iter(meta))]
    checks = {k:reset_comparison(ref,r) for k,r in raw.items()}
    same_camera = all(r["external_camera"]==ref["external_camera"] for r in raw.values())
    require(same_camera,"cannot compare different cameras")
    report = dict(comparison="synchronous physical time, terminal poses held",reference=next(iter(meta)),
                  reset_checks=checks)
    def stamp(k,t):
        m = meta[k]
        end = m["last_displayed_step"]
        done = t>=end
        txt = f"{LABEL[k]}   ·   "+(f'{m["status"]}  {end/20:.2f}s' if done else f"{t/20:05.2f}s")
        return txt,(GREEN if m["success"] else AMBER) if done else AQUA
    with ExitStack() as stack:
        archives = {k:stack.enter_context(zipfile.ZipFile(source_of(m)/"rgb.zip")) for k,m in meta.items()}
        dest = path/("comparison"+version+".mp4")
        main = stack.enter_context(Movie(dest,crf=16,threads=5))
        final = max(m["last_displayed_step"] for m in meta.values())
        detail = None
        if "expert" in meta and "query" in meta:
            detail = stack.enter_context(Movie(path/("expert_vs_query"+version+".mp4"),threads=4))
            pair_end = max(meta[k]["last_displayed_step"] for k in ("expert","query"))
        for i in range(final+1):
            tiles, pair = [],[]
            for k in layout:
                if k not in meta:
                    tiles.append(lines(480,392,[(LABEL[k],GREY),"No recording in this edition"],18))
                    continue
                j = min(i,meta[k]["last_displayed_step"])
                x = rgb(archives[k],"external",j)
                tiles.append(tile(x,480,392,*stamp(k,i)))
                if detail and i<=pair_end and k in ("expert","query"):
                    v = {key:rgb(archives[k],key,j) for key in VIEWS if key!="agentview"}
                    v["external"] = x
                    frame = np.vstack([header(meta[k],j,"External   /   Wrist   /   Tactile",960),focus(v)])
                    pair.append(frame)
            tiles.append(lines(480,392,[(TITLE[task],TEXT),(f"Scene {seed}    ·    Step {i:03}",AQUA),
                f"Simulation time   {i/20:05.2f} s", "20 Hz    ·    1x   /   external view",
                ("Finished runs hold the last frame",GREY),("Success",GREEN),
                ("Timeout or termination",AMBER)],21,inset=20))
            mosaic = np.vstack([np.hstack(tiles[:4]),np.hstack(tiles[4:8])])
            if version=="_eight":
                bar = lines(1920,56,[f"{TITLE[task]}     /     Scene {seed}     /     Step {i:03}     /     {i/20:.2f} s     /     20 Hz     /     Last frame held after termination"],21,inset=14)
                mosaic = np.vstack([bar,mosaic])
            main.frame(mosaic)
            if pair:
                detail.frame(np.hstack(pair))
    for movie in (main,detail):
        if movie:
            report[movie.path.name] = verify(movie.path,movie.n,20)
    write(path/("comparison"+version+".json"),report)
    print("SYNCHRONIZED",dest,list(meta),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs",nargs="+")
    p.add_argument("--compare",choices=TITLE)
    p.add_argument("--scene",type=int,default=9000)
    p.add_argument("--version",choices=("", "_first3","_six","_eight"),default="")
    args = p.parse_args()
    for run in args.runs or ():
        publish(run)
    if args.compare:
        comparison(args.compare,args.scene,args.version)
