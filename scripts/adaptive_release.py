"""Mechanical release criteria. Never filter on scores, outcomes or model rank."""
from pathlib import Path
import argparse
import json
import subprocess
from fractions import Fraction

import numpy as np

from adaptive_dispatch import ledger, Node
from adaptive_plan import emit, encoded, read, require, sha, authorize
from adaptive_rollouts import TASKS, FIRST


def video_check(video,n,hz):
    cmd=["ffprobe","-v","error","-threads","2","-count_frames","-select_streams","v:0","-show_entries",
         "stream=codec_name,nb_read_frames,avg_frame_rate,width,height","-of","json",str(video)]
    result=subprocess.run(cmd,capture_output=True,check=True)
    require(not result.stderr, "failed video decode")
    stream,=json.loads(result.stdout)["streams"]
    require(int(stream["nb_read_frames"])==n and Fraction(stream["avg_frame_rate"])==hz and
            stream["codec_name"]=="h264","invalid movie")
    return dict(stream,sha256=sha(video))


def pair(root,key):
    task=TASKS[key]
    scene=FIRST[key]
    evidence=[]
    scores=[]
    for idx,mode in enumerate(("Full","D")):
        row=authorize(root,task,mode,0,scene)
        part=f"{task}/{mode}_s0"
        scene_dir=root/"rollout"/part/str(scene)
        media=root/"media"/part/str(scene)
        r=read(scene_dir/"completed.json")
        accepted=read(root/"control/receipts"/f"{key}_{idx:03d}.json")
        deploy=read(root/"control"/f"deploy_{task}_{mode}_s0.json")
        train=read(root/"train"/part/"completed.json")
        require(train["steps"]==train["optimizer_steps"]==8000 and deploy["valid"] and
                train["sha256"]["model.pt"]==deploy["checkpoint_sha256"]==r["checkpoint_sha256"],"identity mismatch")
        require((r["task"],r["mode"],r["seed"],r["scene"])==(task,mode,0,scene) and
                all(accepted[k]==r[k] for k in r),"missing or wrong receipt")
        result=read(media/"score.json")
        scores.append(result)
        if key=="T":
            require(result["official_valid"] and result["receipt_sha256"]==sha(scene_dir/"completed.json"),
                    "invalid raw scoring evidence")
            v=result["episode"]
            require(result["video"]["sha256"]==sha(media/"video.mp4"),"video hash mismatch")
        else:
            require(result["completed_sha256"]==sha(scene_dir/"completed.json"),"invalid raw evidence")
            v=result
        require(all(v[k]==r[k] for k in ("steps","success","seed","scene","mode","checkpoint_sha256")),
                "score not aligned")
        video=video_check(media/"video.mp4",r["steps"]+1,20 if key=="T" else 60)
        evidence.append(dict(mode=mode,scene=scene,config_hash=row["config_hash"],media=video,
                             score_sha256=sha(media/"score.json"),receipt_sha256=sha(scene_dir/"completed.json"),
                             model_sha256=r["checkpoint_sha256"]))
    if key=="T":
        from adaptive_tac_score import compare_pair
        control=compare_pair(*scores)
        require(control["same_first_noise"],"unpaired policy noise")
        control["rgb_error"]={}
        for name in ("agentview","wristview"):
            frames=[]
            for mode,v in zip(("Full","D"),scores):
                raw=root/f"rollout/{task}/{mode}_s0/{scene}/raw/{name}.rgb"
                length=raw.stat().st_size//(v["episode"]["steps"]+1)
                frames.append(np.fromfile(raw,np.uint8,length).astype(np.int16))
            x=np.abs(frames[1]-frames[0])
            control["rgb_error"][name]=dict(mae=float(x.mean()),max=int(x.max()))
    else:
        with np.load(root/f"rollout/{task}/Full_s0/{scene}/trajectory.npz") as a, np.load(
                root/f"rollout/{task}/D_s0/{scene}/trajectory.npz") as b:
            control={n:float(np.abs(a[n][0]-b[n][0]).max()) for n in ("q","item","green","orange")}
    return dict(pair_checks=control,evidence=evidence)


def release(root,task,evidence,host=None):
    src=root/"control"/f"expand_{task}.json"
    gate=dict(task=task,engineering_accepted=True,protocol_sha256=sha(root/"control/protocol.json"),**evidence)
    emit(src,encoded(gate))
    host=host or Node(root,"h200")
    dest=host.r+"/control/"+src.name
    host.sync(src,dest,extra=["--ignore-existing"])
    host.sh(f'echo "{sha(src)}  {dest}"|sha256sum -c -')
    ledger(root,"expanded",task=task,gate_sha256=sha(src))
    print("EXPAND",task,sha(src),str(evidence.get("pair_checks",""))[-400:],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("platform",choices=("T","U"))
    a=p.parse_args()
    release(a.run,TASKS[a.platform],pair(a.run,a.platform))
