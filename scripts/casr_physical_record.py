"""Capture physical rollouts without adding fields to the policy request.

M03 video is a separately measured replay of the archived setpoints. The original
288 closed loops remain the only scoring population. OpenViTac classification videos are
recorded during the original online runs (including the official expert reference).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from collect_casr_crossed import PREFIX, paired_task, save_json, sha, canonical
from collect_openvitac_native import RELEASE,protocol
from openvitac_transfer import block_pose,observe
from tacmind_rollout import read,require

WEIGHT = "weight_classification"
HARDNESS = "hardness_classification"
GROUP = "g100"
MASS = 0
CASES = [(0,"query"),(1,"query"),(0,"query_other_touch"),(0,"query_other_layout"),
         (0,"parallel"),(1,"parallel")]


def scorer_objects(metadata, selected):
    """Resolve native task-specific prim names only in the evidence recorder."""
    table = {
        "weight_label": (WEIGHT, {"heavy": "heavy_block", "light": "light_block"}),
        "hardness_label": (HARDNESS, {"hard": "hard_red_block", "soft": "soft_red_block"}),
    }
    fields = [k for k in table if k in metadata]
    require(len(fields) == 1, "unknown or ambiguous classification task")
    key = fields[0]
    task, objects = table[key]
    label = metadata[key]
    require(objects.get(label) == selected, "wrong primary object")
    return task, label, next(x for x in objects.values() if x != selected)


class RecordedScene:
    def __init__(self,env,base,tag):
        self.env,self.base,self.tag = env,base,tag
        base.mkdir(exist_ok=True,parents=True)
        self.file = base/(tag+".zip")
        self.frames = zipfile.ZipFile(self.file,"x",allowZip64=True)
        self.rows = []
        self.ticks = []
        self.selected = env.randomization.contact_object.rsplit("/",1)[-1]
        task,label,self.other = scorer_objects(env.randomization.metadata,self.selected)
        self.info = dict(task=task,label=label,
                         target_plate=env.randomization.metadata["target_plate"],
                         goal=np.asarray(env.scene.object_pose(env.randomization.metadata["target_plate"])[0]).tolist(),
                         other_goal=np.asarray(env.scene.object_pose("yellow_plate" if
                             env.randomization.metadata["target_plate"]=="blue_plate" else "blue_plate")[0]).tolist(),
                         selected=env.randomization.contact_object,release=RELEASE,dt=1/120)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.frames.close()

    def add(self,obs,last=False,command=None):
        import cv2
        t = len(self.rows)
        pad = obs.tactile
        pos,source = block_pose(self.env,obs)
        sides = [pad.pads[k] for k in ("left","right")]
        obj = pad.objects.get(self.selected)
        other = pad.objects.get(self.other)
        q = obj.pose_xyzw[3:] if obj is not None and obj.valid else self.env.scene.object_pose(
                self.env.randomization.contact_object)[1]
        row = dict(tick=t,xyz=pos,quat=np.array(q),object_sensor=source=="tactile_object",
                   ee=np.array(obs.ee_pos),state=np.array(obs.state,dtype="f"),
                   contact_vertices=np.array([s.contact_vertices for s in sides]),
                   contact_count=np.array([s.contact_count for s in sides]),
                   min_sd_mm=np.array([s.contact_min_sd_mm if s.contact_min_sd_mm is not None else np.nan
                                       for s in sides]),pad_valid=np.array([s.valid for s in sides]),
                   stale=np.array([pad.stale,pad.finger_stale]+[s.stale for s in sides]),
                   pad_step=pad.physx_step,pad_seq=pad.seq,pressure=np.array([np.linalg.norm(s.contact_gradient)
                                                                            for s in sides]),
                   other_xyz=np.array(other.pose_xyzw[:3]) if other is not None and other.valid else np.full(3,np.nan))
        if command is not None:
            row["sent"] = np.array(command)
        self.rows.append(row)
        if t%2==0 or last:
            self.ticks.append(t)
            for k,x in (("head",obs.images["head"]),("wrist",obs.images["wrist"]),
                        ("left",pad.tactile_marker_rgb["left"]),("right",pad.tactile_marker_rgb["right"])):
                rgb = np.asarray(x)[:,:,:3]
                require(rgb.dtype==np.uint8,"unexpected camera format")
                ok,buf = cv2.imencode(".jpg",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY,96])
                require(ok,"could not encode camera")
                self.frames.writestr(f"{k}/{t:05}.jpg",buf.tobytes())

    def finish(self,**fields):
        self.frames.close()
        z = {k:np.stack([row[k] for row in self.rows]) for k in self.rows[0]}
        z["frame_ticks"] = np.array(self.ticks)
        if "sent" in self.rows[-1]:
            z["sent"] = np.stack([r["sent"] for r in self.rows[1:]])
        trace = self.file.with_suffix(".npz")
        with trace.open("xb") as f:
            np.savez_compressed(f,**z)
        meta = dict(**self.info,**fields,n=len(self.rows)-1,frames=len(self.ticks),
                    trace_sha256=sha(trace),frames_sha256=sha(self.file))
        save_json(self.file.with_suffix(".json"),meta)
        return meta


def check_saved(base,tag):
    path = base/(tag+".json")
    if not path.is_file():
        return False
    m = read(path)
    require(sha(path.with_suffix(".npz"))==m["trace_sha256"] and
            sha(path.with_suffix(".zip"))==m["frames_sha256"],"incomplete recording")
    return True


def playback(env,task,root,out,layout,arm):
    tag = f"l{layout}_m{MASS}_{arm}"
    if check_saved(out,tag):
        return
    src = root/"takeover"/GROUP/tag
    data = read(src/"result.json")
    require(data["sha256"]==sha(src/"trace.npz") and data["arm"]==arm and data["layout"]==layout,
            "incorrect trace")
    with np.load(src/"trace.npz") as f:
        ref,targets = f["objects"],f["targets"]
    require(ref.shape==(97,3) and targets.shape==(48,8),"invalid handoff")
    obs = env.reset(seed=MASS)
    expert = task.expert(task)
    with RecordedScene(env,out,tag) as rec:
        rec.add(obs)
        for _ in range(PREFIX):
            act = expert.step(env.scene)
            require(act is not None and expert.steps.index<4,"late expert command")
            obs = env.step(act).obs
            rec.add(obs)
        require(expert.steps.index==3,"wrong handoff")
        for target in targets:
            for _ in range(2):
                rec.add(env.step(target).obs)
        xyz = np.stack([s["xyz"] for s in rec.rows[PREFIX:]])
        max_error = np.linalg.norm(xyz-ref,axis=1).max()*1000
        end = (xyz[-1,1]-xyz[0,1])*1000*np.sign(data["goal"][1])
        rec.finish(source=str(src),reference_sha256=data["sha256"],group=GROUP,mass=MASS,
                   arm=arm,layout=layout,prefix=PREFIX,replay_max_position_error_mm=float(max_error),
                   replay_signed_motion_mm=float(end),original_signed_motion_mm=data["signed_object_y_mm"])
    print("PLAYBACK",tag,"mm",round(float(end),3),"max error",round(float(max_error),3),flush=True)


def expert_reference(env,task,out,task_id=WEIGHT):
    seed = protocol(task_id)["control_scenes"][0]
    if check_saved(out,"expert"):
        return
    obs = env.reset(seed=seed)
    actor = task.expert(task)
    order = tuple(env.scene.arm.joint_names)
    ids = [order.index(k) for k in (*task.embodiment.arm.arm_joints,*task.embodiment.gripper.joints)]
    with RecordedScene(env,out,"expert") as rec:
        rec.add(obs)
        for tick in range(env.max_steps):
            command = actor.step(env.scene)
            require(command is not None,"expert ended before official success")
            end = env.step(command)
            rec.add(end.obs,end.success or end.truncated,canonical(end.obs.raw.action,ids))
            if end.success or end.truncated:
                break
        rec.finish(arm="expert",seed=seed,success=bool(end.success),truncated=bool(end.truncated))
    print("EXPERT",seed,tick+1,end.success,flush=True)


def main():
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    p = argparse.ArgumentParser()
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--case",choices=("m03a","m03b","weight","hardness"),required=True)
    args = p.parse_args()
    require(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==RELEASE,"wrong release")
    task_id = HARDNESS if args.case=="hardness" else WEIGHT
    base = resolve_task(task_id,sensor="gsmini")
    sim.require_tactile_worker(base.actors,tactile_worker=True)
    with sim.launch(dt=1/120) as cfg:
        if args.case in ("weight","hardness"):
            with sim.Env(base,cfg,evaluate_success=True) as env:
                expert_reference(env,base,args.out/("openvitac_"+args.case)/"expert",task_id)
        else:
            layout = int(args.case=="m03b")
            task = paired_task(base,GROUP,layout)
            out = args.out/"m03_crossed"/"playback"
            with sim.Env(task,cfg,evaluate_success=False) as env:
                for l,arm in CASES:
                    if l==layout:
                        playback(env,task,args.cohort,out,l,arm)
        print("FINISHED",args.case,flush=True)


if __name__=="__main__":
    main()
