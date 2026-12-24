"""Normal clean51 closed-loop deployment. Environment-only fields never cross the model channel."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

from casr_stdio import Channel
from openvitac_transfer import pack_history, receive, send
from tacmind_rollout import checksum, read, require
from univtac_data import CAMERAS, TACTILE, MODES, EXEC, H, REV, SEEDS, TASK, sensors

RGB = ("act", "diffusion")


def policy_input(history, arm):
    if arm in RGB:
        # DP needs consecutive boundaries. The FM video buffer uses a stride of two.
        a,b=history[-2],history[-1]
        return RGB.index(arm),dict(state=np.stack((a[0],b[0])),rgb=np.stack((a[1],b[1])))
    return MODES.index(arm),pack_history(history)


def policy_block(answer,arm):
    y=answer["target"]
    if arm in RGB:
        u=answer["block"].copy()
        u[:,7]*=.04
        first=int(arm=="diffusion")
        np.testing.assert_array_equal(y,u[first:first+EXEC])
    else:
        u=y
        first=0
    require(u.shape==(H,8) and u.dtype==np.float32 and np.isfinite(u).all(),"invalid policy target")
    return u,u[first:first+EXEC]


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, default=lambda x:x.tolist())


def snapshot(task, archive, step):
    import cv2
    def cpu(t):
        return t.detach().cpu().numpy().copy()
    obs = task._get_observations()
    views = [cpu(obs["observation"][k]["rgb"]) for k in CAMERAS]
    pads = [cpu(obs["tactile"][k]["rgb_marker"]) for k in TACTILE]
    q = cpu(obs["embodiment"]["joint"])
    inputs = sensors(q,views,pads)
    # Log only, labels and privileged state are never used to select an action.
    row = dict(physical=int(task._physics_step_count), q=q, ee=cpu(obs["embodiment"]["ee"]),
               item=cpu(obs["actor"][task.choice+"_prism"]),
               orange=cpu(obs["actor"]["orange_pad"]),green=cpu(obs["actor"]["green_pad"]),
               success=bool(task.check_success()))
    for name,x in zip(CAMERAS+TACTILE, views+pads):
        ok,b=cv2.imencode(".jpg",cv2.cvtColor(x,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96])
        require(ok,"encoding failure")
        archive.writestr(f"{step:04d}/{name}.jpg",b.tobytes())
    return inputs,row


def trial(task,folder,arm,seed,ch,weight,seen):
    import torch
    folder.mkdir(parents=True,exist_ok=False)
    # Give upstream's native video and metadata their own episode directory.
    task.cfg.save_dir=folder/"native"
    task.mode="eval"
    task.reset(seed=seed,instructions=seen)
    task.mean_steps=task.cfg.step_lim
    require(task.plan_success and task.take_action_cnt==0 and not task.eval_success,"invalid environment reset")
    start=time.perf_counter()
    states,commands,blocks,ms=[],[],[],[]
    early=False
    print("START",TASK,seed,arm,task.choice,flush=True)
    # Identical cadence to the upstream policy loop. Read each boundary once.
    with zipfile.ZipFile(folder/"rgb.zip","x",allowZip64=True) as archive:
        first,row=snapshot(task,archive,0)
        history=deque([first]*32,maxlen=32)
        states.append(row)
        pending=deque()
        while task.take_action_cnt < task.cfg.step_lim:
            if not pending:
                before=time.perf_counter()
                k,packet=policy_input(history,arm)
                send(ch,key=np.asarray([k,seed,len(commands)]),**packet)
                answer=receive(ch)
                ms.append(1000*(time.perf_counter()-before))
                y,prefix=policy_block(answer,arm)
                pending.extend(prefix)
                blocks.append(y)
            u=pending.popleft().copy()
            executed,_=task.take_action(torch.as_tensor(u,device=task.device),action_type="qpos",force=False)
            require(executed,"controller reported failure")
            commands.append(u)
            inputs,row=snapshot(task,archive,len(commands))
            history.append(inputs)
            states.append(row)
            require(task.take_action_cnt==len(commands) and states[-1]["physical"]-states[-2]["physical"]==2,
                    "incorrect action count or physics decimation")
            if task.eval_success:
                break
            if task.check_early_stop():
                early=True
                break
    success=bool(task.eval_success)
    dt=time.perf_counter()-start
    reason="success" if success else "early_stop" if early else "step_limit"
    require(success==bool(states[-1]["success"]) and (success or early or len(commands)==300),
            "terminal status inconsistent")
    task.clean_cache(result="success" if success else "failed")
    z={k:np.stack([s[k] for s in states]) for k in states[0]}
    z.update(target=np.stack(commands),predicted=np.stack(blocks),worker_ms=np.asarray(ms),
             time=np.arange(len(states))/60)
    first=int(arm=="diffusion")
    np.testing.assert_array_equal(z["target"],z["predicted"][:,first:first+EXEC].reshape(-1,8)[:len(commands)])
    with (folder/"trajectory.npz").open("xb") as f:
        np.savez_compressed(f,**z)
    result=dict(task=TASK,policy=arm,train_seed=0,scene=seed,choice=task.choice,steps=len(commands),
                contact_initialization="official pre_move",success=success,reason=reason,clock_hz=60,
                goal="orange" if task.choice=="rough" else "green",
                checkpoint=weight,elapsed_s=dt,replans=len(ms),max_steps=300,force=False,
                files={k:checksum(folder/k) for k in ("trajectory.npz","rgb.zip")})
    write(folder/"result.json",result)
    print("RESULT",TASK,seed,arm,success,reason,len(commands),flush=True)
    return result


def reuse(dest,plan):
    """Adopt only sealed episodes under an identical deployment contract, without following symlinks."""
    import shutil
    contract = read(dest/"plan.json")
    adopted = {}
    for previous in sorted(dest.parent.glob("*/plan.json")):
        if previous.parent==dest or previous.is_symlink():
            continue
        prior = read(previous)
        if prior != contract:
            continue
        for seed,mode in plan["cases"]:
            key=f"{seed}_{mode}"
            d=previous.parent/key
            if not (d/"result.json").is_file() or d.is_symlink():
                continue
            r=read(d/"result.json")
            files=r["files"]
            require(r["scene"]==seed and r["policy"]==mode and r["train_seed"]==0 and
                    r["checkpoint"]==plan["weights"][mode] and set(files)=={"rgb.zip","trajectory.npz"} and
                    0<r["steps"]<=300 and (r["success"] or r["reason"]=="early_stop" or r["steps"]==300)
                    and all(not (d/k).is_symlink() and checksum(d/k)==v for k,v in files.items()),
                    f"failed reuse check {key}")
            if key in adopted:
                require(checksum(dest/key/"result.json")==checksum(d/"result.json"),"ambiguous earlier results")
                continue
            target=dest/key
            target.mkdir()
            for k in [*files,"result.json"]:
                shutil.copyfile(d/k,target/k)
                require(checksum(d/k)==checksum(target/k),"prior row transfer failed")
            adopted[key]=dict(source=previous.parent.name,result=checksum(d/"result.json"))
    write(dest/"reused.json",adopted)
    return adopted


def main():
    from envs.utils.env_parser import create_task_env,load_task_config
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rgb",action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    args.enable_cameras=True
    args.num_envs=1
    args.livestream=0
    cfg,source=load_task_config("clean51")
    seen=read(Path("instructions")/(TASK+".json"))["seen"]
    ch=Channel(os.dup(3),os.dup(4),timeout=2400)
    packet=receive(ch)
    modes=RGB if args.rgb else MODES
    n=len(modes)
    if args.rgb:
        require(int(packet["execution"])==EXEC and int(packet["task"])==-1,"incorrect RGB task")
    checks=packet["preflight" if args.rgb else "checks"]
    require(packet["weights"].shape==(n,32) and checks.shape==((2,) if args.rgb else (4,3,2))
            and np.isfinite(checks).all(),"incorrect preflight")
    weights={k:v.tobytes().hex() for k,v in zip(modes,packet["weights"])}
    cases=[(seed,mode) for i,seed in enumerate(SEEDS) for mode in modes[i%n:]+modes[:i%n]]
    dest=args.out
    plan=dict(task=TASK,upstream=REV,config=checksum(source),seeds=SEEDS,train_seed=0,cases=cases,
              weights=weights,preflight=checks,scope="development clean51 from native reset",
              prefix_start={k:int(k=="diffusion") for k in modes},
              label="qpos at t+1",offset=1,clock=60,decimation=2,horizon=H,prefix=EXEC,step_lim=300,
              score="task.eval_success latched in task.take_action",expert_screening=False,
              instruction=seen,video_clock="rgb.zip includes reset and every 60 Hz control boundary")
    files=("eval_univtac.py","univtac_data.py","openvitac_transfer.py")
    files+=(("native_rgb_worker.py","train_native_rgb.py","train_rgb_baseline.py") if args.rgb else
            ("univtac_worker.py","openvitac_fm.py","openvitac_readout.py"))
    plan.update(implementation={k:checksum(Path(__file__).with_name(k)) for k in files})
    write(dest/"plan.json",plan)
    adopted=reuse(dest,plan)
    print("CHECK",TASK,weights,flush=True)
    app=AppLauncher(args).app
    task=None
    try:
        env=create_task_env(TASK,cfg,source.stem,"eval",device=args.device,save_dir=dest/"isaac")
        task=env.task
        require(task.cfg.decimation==2 and abs(float(task.physics_dt)-1/120)<1e-7 and
                task.cfg.step_lim==300 and env.timing.action_stride==1,"incorrect clean51 timing")
        rows=[]
        # A prior interrupted process can only contribute a complete, verified row.
        # Keep the same simulation and reset order on first execution.
        for seed,mode in cases:
            key=f"{seed}_{mode}"
            folder=dest/key
            if key in adopted:
                row=read(folder/"result.json")
                require(row["checkpoint"]==weights[mode] and row["scene"]==seed and row["policy"]==mode and
                        all(checksum(folder/k)==v for k,v in row["files"].items()),"different completed row")
                print("REUSED",seed,mode,adopted[key],flush=True)
                continue
            rows.append(trial(task,folder,mode,seed,ch,weights[mode],seen))
        send(ch)
        calls=int(receive(ch)["calls"])
        require(calls==sum(r["replans"] for r in rows),"worker call mismatch")
        full={f"{seed}_{mode}":read(dest/f"{seed}_{mode}"/"result.json") for seed,mode in cases}
        write(dest/"complete.json",dict(results=full,successes=sum(r["success"] for r in full.values()),
                                       episodes=len(full),calls_this_run=calls,plan=checksum(dest/"plan.json")))
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if task is not None:
            task.close()
        app.close()


if __name__=="__main__":
    main()
