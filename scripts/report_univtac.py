"""Audit clean51 grasp_classify with native truth and 60 Hz RGB, wrist and marker images."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from casr_movie import (AQUA, AMBER, GREEN, TEXT, Movie, lines, read,
                        require, save_preview, sha, tile, verify, write)
from eval_univtac import RGB
from univtac_data import CAMERAS, TACTILE, H, EXEC, TASK, REV, SEEDS, MODES

NAMES = dict(vision="FM-DiT Vision",parallel="FM-DiT Parallel",query="CASR Query",hybrid="CASR Hybrid",
             act="ACT",diffusion="Diffusion Policy")
ROOT=Path("runs/univtac_20261223")
MAIN=Path("runs/casr_main_experiments")
CLOCK=60


def rotation(q):
    """Pose.tolist uses a unit quaternion in wxyz order."""
    q=np.asarray(q,dtype=np.float64)
    length=np.linalg.norm(q,axis=-1)
    np.testing.assert_allclose(length,1,atol=1e-4)
    w,x,y,z=np.moveaxis(q/length[...,None],-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                     2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                     2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1).reshape(q.shape[:-1]+(3,3))


def local_pose(item,pad):
    # Task.pre_move fixes the target pose at reset. Its +15 mm offset uses local Z.
    basis=rotation(pad[3:])
    pos=(item[:,:3].astype(float)-pad[:3])@basis-[0.,0.,.015]
    cosine=rotation(item[:,3:])[:,:,2]@basis[:,2]
    return pos,cosine


def predicate(pos,cos):
    return (np.abs(pos)<np.array([.020,.020,.010])).all(1)&(cos>.965)


def assess(item,goal,other):
    delta,cos=local_pose(item,goal)
    wrong,opp=local_pose(item,other)
    ok=predicate(delta,cos)
    dist=np.linalg.norm(delta,axis=1)
    # Failure descriptors are diagnostic only. Never replace the simulator outcome.
    if ok[-1]:
        stage="success"
    elif predicate(wrong,opp).any():
        stage="other_pad_pose_reached"
    elif (np.abs(delta[:,:2])<.02).all(1).any():
        stage="above_or_near_target_without_valid_pose"
    elif np.linalg.norm(wrong[-1,:2])<np.linalg.norm(delta[-1,:2]):
        stage="ended_closer_to_other_pad"
    else:
        stage="outside_target_xy"
    info=dict(stage=stage,min_goal_mm=float(dist.min()*1000),nearest_step=int(np.argmin(dist)),
              final_goal_mm=float(dist[-1]*1000),final_target_error_mm=(delta[-1]*1000).tolist(),
              final_cosine=float(cos[-1]),initial_height_mm=float(item[0,2]*1000),
              other_pad_predicate_ever=bool(predicate(wrong,opp).any()))
    return ok,info,dist


def validate(folder,plan,proof,mode,seed):
    key=f"{seed}_{mode}"
    d=folder/key
    r=read(d/"result.json")
    n=r["steps"]
    calls=(n+EXEC-1)//EXEC
    require(0<n<=300 and r==proof["results"][key] and r["task"]==TASK and r["policy"]==mode and
            r["checkpoint"]==plan["weights"][mode] and not r["force"] and r["train_seed"]==0 and
            r["clock_hz"]==CLOCK and r["scene"]==seed and calls==r["replans"] and
            r["choice"] in ("rough","plain") and r["goal"]==("orange" if r["choice"]=="rough" else "green") and
            (r["success"] and r["reason"]=="success" or not r["success"] and n==300 and r["reason"]=="step_limit")
            and set(r["files"])=={"rgb.zip","trajectory.npz"} and all(sha(d/k)==v for k,v in r["files"].items()),
            f"invalid result {key}")
    with np.load(d/"trajectory.npz") as a:
        for k,name in (("physical",()),("q",(9,)),("ee",(7,)),("item",(7,)),("orange",(7,)),
                       ("green",(7,)),("time",()),("success",())):
            require(a[k].shape==(n+1,*name) and np.isfinite(a[k]).all(),f"invalid {k} for {key}")
        require(a["predicted"].shape==(calls,H,8) and a["target"].shape==(n,8) and
                np.isfinite(a["predicted"]).all() and a["worker_ms"].shape==(calls,) and
                (a["worker_ms"]>0).all() and np.isfinite(a["worker_ms"]).all(),"invalid action shape")
        first=int(mode=="diffusion")
        require(plan["prefix_start"][mode]==first,"incorrect prefix index")
        np.testing.assert_array_equal(a["target"],a["predicted"][:,first:first+EXEC].reshape(-1,8)[:n])
        np.testing.assert_array_equal(a["time"],np.arange(n+1)/CLOCK)
        np.testing.assert_array_equal(np.diff(a["physical"]),np.full(n,2))
        other="green" if r["goal"]=="orange" else "orange"
        ok,info,dist=assess(a["item"],a[r["goal"]][0],a[other][0])
        np.testing.assert_array_equal(ok,a["success"])
        require(not ok[:-1].any() and bool(ok[-1])==r["success"],"success mismatch")
        finger=a["target"][:,7]
        reset={k:a[k][0].tolist() for k in ("q","ee","item","green","orange")}
        info.update(success=r["success"],scene=seed,policy=mode,choice=r["choice"],goal=r["goal"],
                   initial=reset,steps=n,reason=r["reason"],replans=calls,score_reproduced=True,
                   finger_outside=int(((finger<0)|(finger>.04)).sum()),min_finger_m=float(finger.min()),
                   max_finger_m=float(finger.max()),raw_result=str(d/"result.json"),result_sha256=sha(d/"result.json"))
    return info,dist


def observation(stream,t,name):
    b=stream.read(f"{t:04d}/{name}.jpg")
    x=cv2.imdecode(np.frombuffer(b,dtype="u1"),cv2.IMREAD_COLOR)
    expected=(270,480,3) if name in CAMERAS else (240,320,3)
    require(x is not None and x.shape==expected and x.max()>10,f"missing or blank {name} at {t}")
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)


def status(row,t):
    if t<row["steps"]:
        return "Running",AQUA
    return ("Success",GREEN) if row["success"] else ("Step limit",AMBER)


def render_one(folder,output,info,dist):
    output.parent.mkdir(exist_ok=True,parents=True)
    source=folder/"rgb.zip"
    h=sha(source)
    receipt=output.with_suffix(".json")
    if receipt.exists():
        m=read(receipt)
        require(m["source"]==h and m["video"]["sha256"]==sha(output) and
                m["result"]==info["result_sha256"],"inconsistent video")
        return
    n=info["steps"]
    views=CAMERAS+TACTILE
    preview=[]
    with ZipFile(source) as z,Movie(output,fps=CLOCK) as m:
        require(len(z.infolist())==(n+1)*4 and len(set(z.namelist()))==(n+1)*4,"missing or repeated camera")
        unique={k:len({z.getinfo(f"{i:04d}/{k}.jpg").CRC for i in range(n+1)}) for k in views}
        require(all(unique[k]>1 for k in CAMERAS),"static camera recording")
        for t in range(n+1):
            label,color=status(info,t)
            x=[observation(z,t,k) for k in views]
            title=lines(960,68,[(f"UniVTAC     /     Grasp & classify     /     {NAMES[info['policy']]}     /     Scene {info['scene']}",TEXT),
                  (f"{t/60:.2f} s    •    Step {t:03d}    •    {label}    •    {info['choice']} → {info['goal']}    •    Target distance {dist[t]*1000:.1f} mm",color)],20)
            upper=np.hstack([tile(a,480,302,b) for a,b in zip(x[:2],("Head","Wrist"))])
            lower=np.hstack([tile(a,480,272,b) for a,b in zip(x[2:],("Left tactile","Right tactile"))])
            frame=np.vstack([title,upper,lower])
            m.frame(frame)
            if t in (0,n//2,n):
                preview.append(frame)
    v=verify(output,n+1,60,100)
    save_preview(output.with_suffix(".jpg"),preview)
    write(receipt,dict(source=h,result=info["result_sha256"],video=v,unique_crc=unique))


def compare(directory,seed,cohorts):
    output=directory/f"seed_{seed}"/"comparison.mp4"
    examples=[(p[f"{seed}_{m}"],d[f"{seed}_{m}"]) for p,d in cohorts for m in NAMES if f"{seed}_{m}" in p]
    require(len(examples) in (4,6) and len({x["choice"] for x,_ in examples})==1,"incompatible trials")
    cols=len(examples)//2
    n=max(r["steps"] for r,_ in examples)
    receipt=output.with_suffix(".json")
    sources={r["policy"]:r["result_sha256"] for r,_ in examples}
    if receipt.exists():
        r=read(receipt)
        require(r["video"]["sha256"]==sha(output) and r["sources"]==sources,"unrelated comparison")
        return
    preview=[]
    with ExitStack() as stack, Movie(output,fps=CLOCK,threads=4) as movie:
        zips=[stack.enter_context(ZipFile(Path(r["raw_result"]).parent/"rgb.zip")) for r,_ in examples]
        for i in range(n+1):
            tiles=[]
            for (r,dist),z in zip(examples,zips):
                step=min(i,r["steps"])
                text,color=status(r,step)
                label=lines(480,60,[NAMES[r["policy"]],(f'{text}    ·    Step {step}    ·    {1000*dist[step]:.1f} mm to goal',color)],18)
                tiles.append(np.vstack([label,observation(z,step,"head")]))
            header=lines(480*cols,76,[f"UniVTAC     /     Grasp & classify     /     Scene {seed}     /     {i/60:.2f} s",
                     (f"Target     {examples[0][0]['choice']} → {examples[0][0]['goal']}     /     60 Hz     /     Last frame held after termination",AQUA)],21)
            frame=np.vstack([header,np.hstack(tiles[:cols]),np.hstack(tiles[cols:])])
            movie.frame(frame)
            if i in (0,n//2,n):
                preview.append(frame)
    save_preview(output.with_suffix(".jpg"),preview)
    write(receipt,dict(video=verify(output,n+1,CLOCK,136),sources=sources))


def alignment(episodes):
    trials=[]
    for s in SEEDS:
        cohort=[v for v in episodes.values() if v["scene"]==s]
        require(len({r["choice"] for r in cohort})==1,"inconsistent prism label")
        def spread(k,cut):
            a=np.stack([r["initial"][k] for r in cohort])
            return float(np.linalg.norm(a[:,None,cut]-a[None,:,cut],axis=2).max())
        def angle(k):
            a=np.stack([r["initial"][k][3:] for r in cohort])
            q=a/np.linalg.norm(a,axis=-1)[:,None]
            return float(np.degrees(2*np.arccos(np.clip(np.abs(q@q.T),0.,1.))).max())
        trials.append(dict(seed=s,choice=cohort[0]["choice"],policies=len(cohort),
               pairwise_max_joint_norm_mrad=spread("q",slice(7))*1000,
               pairwise_max_finger_norm_mm=spread("q",slice(7,None))*1000,
               **{k+"_position_mm":spread(k,slice(3))*1000 for k in ("item","ee","orange","green")},
               **{k+"_rotation_deg":angle(k) for k in ("item","ee","orange","green")}))
    return trials


def audit(run,videos):
    root=ROOT/"output"/run
    require(Path(run).name==run and (root/"exit_code").read_text().strip()=="0","execution did not exit cleanly")
    proof=read(root/"complete.json")
    plan=read(root/"plan.json")
    op="rgb" if list(plan["weights"])==list(RGB) else "control"
    arms=MODES if op=="control" else RGB
    receipt=verify_termination(root,op,proof)
    require(sha(root/"plan.json")==proof["plan"] and plan["upstream"]==REV and
            plan["config"]==sha(ROOT/"UniVTAC/task_config/clean51.yml") and plan["task"]==TASK and
            plan["seeds"]==list(SEEDS) and not plan["expert_screening"] and plan["train_seed"]==0 and
            (plan["clock"],plan["decimation"],plan["prefix"],plan["horizon"],plan["offset"],plan["step_lim"])==
            (CLOCK,2,EXEC,H,1,300) and list(plan["weights"])==list(arms),"unexpected plan")
    keys=[f"{s}_{m}" for i,s in enumerate(SEEDS) for m in arms[i%len(arms):]+arms[:i%len(arms)]]
    require([f"{s}_{m}" for s,m in plan["cases"]]==keys==list(proof["results"]) and
            len(keys)==proof["episodes"],"missing or reordered trials")
    rows,dist={},{}
    reused=read(root/"reused.json")
    for seed,mode in plan["cases"]:
        name=f"{seed}_{mode}"
        info,delta=validate(root,plan,proof,mode,seed)
        if name in reused:
            require(info["result_sha256"]==reused[name]["result"],"wrong reused result")
        rows[name],dist[name]=info,delta
    require(proof["successes"]==sum(r["success"] for r in rows.values()) and
            proof["calls_this_run"]==sum(r["replans"] for k,r in rows.items() if k not in reused),
            "inconsistent final counters")
    for k,r in rows.items():
        dest=videos/f"seed_{r['scene']}"/(r["policy"]+".mp4")
        render_one(root/k,dest,r,dist[k])
        r.update(video=str(dest),video_sha256=sha(dest))
    return (rows,dist),dict(run=run,plan=proof["plan"],episodes=rows,reused=reused,termination=receipt,
            source_archive=(root/"source.sha256").read_text().strip(),
            counts={m:sum(r["success"] for r in rows.values() if r["policy"]==m) for m in arms})


def verify_termination(root,op,proof):
    """Cross-check simulator evidence, worker and transport even if the wrapper's grep rejected CR."""
    import subprocess
    seal=root.with_suffix(".sha256")
    require(seal.is_file(),"missing L20 transfer receipt")
    subprocess.run(["sha256sum","--quiet","-c",str(seal.resolve())],cwd=root,check=True)
    bridge=ROOT/"logs"/(root.name+"-bridge")
    bridge_code=int((bridge/"exit_code").read_text())
    code=int((root/"exit_code").read_text())
    require(code==0 and proof["episodes"]==len(proof["results"]) and proof["episodes"]>0,
            "incomplete execution")
    output=(root/"sim.log").read_bytes()
    require(b"Traceback (most recent call last)" not in output,"simulator exception")
    lines=output.decode("utf-8",errors="replace").splitlines()
    used=read(root/"reused.json")
    for k,r in proof["results"].items():
        if k in used:
            prefix=f'REUSED {r["scene"]} {r["policy"]} '
            require(sum(l.startswith(prefix) and used[k]["result"] in l for l in lines)==1,"reuse log")
        else:
            identity=f'RESULT {TASK} {r["scene"]} {r["policy"]} {r["success"]} {r["reason"]} {r["steps"]}'
            require(lines.count(identity)==1,"missing logged result")
    worker=(bridge/"log").read_text(errors="replace").splitlines()
    label=f"COMPLETE {TASK}" if op=="rgb" else "WORKER_COMPLETE"
    require(f'{label} {proof["calls_this_run"]}' in worker,"missing inference completion")
    if (root/"verified").is_file():
        require((root/"verified").read_text().strip()==op and bridge_code==0,"launcher mismatch")
        cause=None
    else:
        # Only the original archive has a known diagnostic grep with a line-start bug.
        # A successful process by itself or a partial result file never admits a run.
        require(op=="rgb" and bridge_code!=0 and not used and
                (root/"source.sha256").read_text().strip()=="72790bfbd4ab3f379665c196f6c741a243f0ab92269ced0a2efc9ed39a9fa0b8"
                and output.count(b"\rRESULT ")==proof["episodes"] and b"\nRESULT " not in output and
                any("simulation client failed 1" in s for s in worker),"unexplained launcher error")
        cause="Historical wrapper rejected CR-prefixed RESULT log lines after successful Python exit."
    return dict(python_exit=code,bridge_exit=bridge_code,launcher_error=cause,
                log_sha256=sha(root/"sim.log"),transfer_receipt_sha256=sha(seal),worker_log_sha256=sha(bridge/"log"))


def replay(root,videos):
    # scripts/replay.py includes a separate 50-step post-action settling phase.
    # The upstream writer saves 1 frame per control at a fixed header rate of 10 fps.
    require((root/"exit_code").read_text().strip()=="0" and
            (root/"verified").read_text().strip()=="replay","unverified expert replay")
    out=videos/"validation_replay"
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for seed in (13,83):
        file,=root.rglob(f"{seed}_qpos_summary.json")
        m=read(file)
        src=file.parent.parent/"video"/f"{seed}_success.mp4"
        track=read(file.with_name(f"{seed}.json"))
        n=len(track)
        require(m["seed"]==seed and m["frame_count"]==n and
                m["configured_decimation"]==2 and m["replay_physics_step_count"]==2*n and
                m["action_stride"]==1 and not m["replay_force"] and m["post_replay_delay_steps"]==50 and
                m["success_during_trajectory"] and m["terminal_eval_success"] and m["success_latched"],
                "replay outcome not reproduced")
        require([r["sample_index"] for r in track]==list(range(n)),"missing replay sample")
        np.testing.assert_array_equal([r["applied_action"] for r in track],[r["target_qpos"][:8] for r in track])
        video=out/f"seed_{seed}.mp4"
        rec=video.with_suffix(".json")
        if rec.is_file():
            receipt=read(rec)
            require(receipt["source"]==sha(src) and receipt["video"]["sha256"]==sha(video)
                    and receipt["summary"]==sha(file),"unrelated replay")
        else:
            source=verify(src,n+50,10.)
            cap=cv2.VideoCapture(str(src))
            try:
                with Movie(video,fps=CLOCK) as movie:
                    for i in range(n+50):
                        ok,bgr=cap.read()
                        require(ok,"early end of replay")
                        phase="Official replay" if i<n else "Post-action settling"
                        label=lines(bgr.shape[1],64,[f"UniVTAC    /    Grasp & classify    /    Validation seed {seed}",
                                    (f"{phase}    /    Step {i+1}    /    {(i+1)/60:.2f} s    /    60 Hz",AQUA)],18)
                        movie.frame(np.vstack([label,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)]))
                    require(not cap.read()[0],"extra replay frame")
            finally:
                cap.release()
            write(rec,dict(source=source["sha256"],summary=sha(file),video=verify(video,n+50,CLOCK,64)))
        results.append(dict(seed=seed,steps=n,delay=50,terminal_success=m["terminal_eval_success"],
                            success_during_trajectory=m["success_during_trajectory"],video=str(video),
                            arm_mae_mrad=m["arm"]["mae"]*1000,finger_mae_mm=m["gripper"]["mae"]*1000,
                            source=str(file),source_sha256=sha(file)))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",default="replay02")
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--out",type=Path,default=MAIN/"univtac_grasp_classify")
    p.add_argument("--videos",type=Path,default=MAIN/"videos/univtac_grasp_classify")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    expert=replay(ROOT/'output'/a.replay,a.videos)
    summaries={}
    episodes={}
    streams=[]
    for run in a.runs:
        pair,packet=audit(run,a.videos)
        require(not set(episodes).intersection(pair[0]),"overlapping policies")
        episodes.update(pair[0])
        streams.append(pair)
        summaries[run]=packet
        print("Verified",run,packet["counts"],flush=True)
    initial=alignment(episodes)
    for seed in SEEDS:
        compare(a.videos,seed,streams)
    for run,packet in summaries.items():
        write(a.out/(run+".json"),packet)
    write(a.out/"resets.json",dict(resets=initial,episodes=len(episodes),expert_validation_replays=expert,
          note="Maximum pairwise distances after official pre_move. Quantify residual mismatch instead of assuming identical resets."))
    print("Pairwise reset differences",initial,flush=True)


if __name__=="__main__":
    main()
