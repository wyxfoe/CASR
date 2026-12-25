"""Record controller readback without changing eval_univtac.trial or its observation sequence."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import numpy as np
from casr_stdio import Channel
from eval_univtac import read, trial, checksum, require, write, receive, send
from fm_vision_probe import dump
from univtac_data import TASK, EXEC, H, SEEDS, MODES, TACTILE, REV

VARIANTS=("native","physical_zero")


class Observer:
    """Only snapshot() invokes this view. Isaac still sees the original task throughout."""
    def __init__(self,task):
        self.task=task
        self.rows=[]

    def __getattr__(self,k):
        return getattr(self.task,k)

    def __setattr__(self,k,v):
        if k in ("mode","mean_steps"):
            setattr(self.task,k,v)
        else:
            object.__setattr__(self,k,v)

    def _get_observations(self):
        obs=self.task._get_observations()
        m=self.task._robot_manager
        r=m.robot
        ids=m._all_ids.detach().cpu().numpy()
        def ordered(a):
            return a[0].detach().cpu().numpy()[ids].copy()
        def press(k):
            z=obs["tactile"][k].get("press_depth")
            return z.max().item() if z is not None else np.nan
        # Read back after the two physics ticks. No extra refresh, render or step.
        self.rows.append(dict(physics=int(self.task._physics_step_count),
            receiver=ordered(r.data.joint_pos_target),sim_buffer=ordered(r._joint_pos_target_sim),
            adopted=ordered(r.root_physx_view.get_dof_position_targets()),
            velocity_target=ordered(r.root_physx_view.get_dof_velocity_targets()),
            stiffness=ordered(r.data.joint_stiffness),damping=ordered(r.data.joint_damping),
            velocity=ordered(r.data.joint_vel),press_mm=np.array([press(k) for k in TACTILE])))
        return obs

    def seal(self,folder,row):
        x={name:np.stack([a[name] for a in self.rows]) for name in self.rows[0]}
        ids=self.task._robot_manager._all_ids.detach().cpu().numpy()
        names=self.task._robot_manager.robot.joint_names
        with np.load(folder/"trajectory.npz") as z:
            np.testing.assert_array_equal(z["physical"],x["physics"])
            delta=x["adopted"][1:]-z["target"][:,[0,1,2,3,4,5,6,7,7]]
            require(len(delta)==row["steps"] and np.isfinite(delta).all(),"invalid PD recording")
        dump(folder/"controller.npz",**x,joint_names=np.array([names[k] for k in ids]))
        return dict(file=checksum(folder/"controller.npz"),result=checksum(folder/"result.json"),
                    arm_rad=float(abs(delta[:,:7]).max()),finger_m=float(abs(delta[:,7:]).max()))


def main():
    from envs.utils.env_parser import create_task_env,load_task_config
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",choices=VARIANTS,required=True)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    args.enable_cameras=True
    args.num_envs=1
    args.livestream=0
    cfg,source=load_task_config("clean51")
    seen=read(Path("instructions")/(TASK+".json"))["seen"]
    dest=args.out
    archive=(dest/"source.sha256").read_text().strip()
    ch=Channel(os.dup(3),os.dup(4),timeout=2400)
    pkt=receive(ch)
    checks=pkt["checks"]
    require(pkt["weights"].shape==(4,32) and checks.shape==(4,3,2) and np.isfinite(checks).all()
            and int(pkt["variant"])==VARIANTS.index(args.variant) and pkt["archive"].tobytes().hex()==archive,
            "wrong preflight or peer")
    weights={k:v.tobytes().hex() for k,v in zip(MODES,pkt["weights"])}
    cases=[(s,"vision") for s in SEEDS]
    files=("eval_univtac.py","univtac_data.py","openvitac_transfer.py","univtac_worker.py",
           "openvitac_fm.py","openvitac_readout.py","fm_vision_probe.py","fm_boundary_worker.py",
           "eval_fm_boundary.py","stage_univtac_sim.sh","univtac_peer.sh")
    official=("envs/grasp_classify.py","envs/_base_task.py","envs/robot/robot_cfg.py","envs/robot/robot.py",
              "envs/sensors/tactile.py","../IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation.py")
    plan=dict(task=TASK,upstream=REV,config=checksum(source),seeds=SEEDS,train_seed=0,cases=cases,
        weights=weights,preflight=checks,variant=args.variant,scope="diagnostic only, not a benchmark",
        prefix_start={"vision":0},label="qpos at t+1",offset=1,clock=60,decimation=2,horizon=H,
        prefix=EXEC,step_lim=300,score="task.eval_success in task.take_action",argv=sys.argv,
        instruction=seen,archive=archive,implementation={k:checksum(Path(__file__).with_name(k)) for k in files},
        simulator={k:checksum(Path(k)) for k in official})
    write(dest/"plan.json",plan)
    print("CHECK",TASK,args.variant,weights["vision"],flush=True)
    app=AppLauncher(args).app
    task=None
    try:
        env=create_task_env(TASK,cfg,source.stem,"eval",device=args.device,save_dir=dest/"isaac")
        task=env.task
        require(task.cfg.decimation==2 and abs(float(task.physics_dt)-1/120)<1e-7
                and task.cfg.step_lim==300 and env.timing.action_stride==1 and H==16 and EXEC==8,"incorrect action clock")
        full,receiver={},{}
        for seed,mode in cases:
            k=f"{seed}_{mode}"
            folder=dest/k
            obs=Observer(task)
            row=trial(obs,folder,mode,seed,ch,weights[mode],seen)
            full[k]=row
            receiver[k]=obs.seal(folder,row)
            write(folder/"controller.json",receiver[k])
        send(ch)
        reply=receive(ch)
        calls=int(reply["calls"])
        require(calls==sum(r["replans"] for r in full.values()),"worker call mismatch")
        write(dest/"complete.json",dict(results=full,successes=sum(r["success"] for r in full.values()),
            episodes=len(full),calls_this_run=calls,plan=checksum(dest/"plan.json"),controller=receiver,
            inputs=reply["packet_sha"].tobytes().hex()))
    finally:
        if task is not None:
            task.close()
        app.close()


if __name__=="__main__":
    main()
