"""D03. Replay expert targets and oracle measured states on paired development resets.

The 60 Hz variants use the end of each two-tick interval as the label for
that interval. Both are intentionally noncausal oracles. No policy is scored.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from collect_casr_crossed import canonical

TASKS = ("weight_classification", "hardness_classification", "pull_drawer")
REPLAYS = ("command120", "command60", "state60")


def summarize_error(x, y):
    diff = (x.astype("d") - y.astype("d")) * 1000
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(diff).all():
        raise ValueError("bad joint series")
    return dict(joint_mrad=float(np.sqrt(np.mean(diff[:,:7]**2))),
                finger_mm=float(np.sqrt(np.mean(diff[:,7]**2))))


def requested(kind, states, commands):
    """Translate the oracle labels to canonical physical commands, before clipping in Env."""
    if states.shape != commands.shape or len(states) < 2:
        raise ValueError("invalid reference trajectory")
    if kind == "command120":
        return commands.copy()
    if kind not in ("command60","state60"):
        raise ValueError(kind)
    idx = np.minimum(np.arange(len(states))//2*2+1,len(states)-1)
    x = (states if kind == "state60" else commands)[idx].copy()
    if kind == "state60":
        x[:,7] = np.clip(x[:,7],0,.039)
    return x


def rollout(env, task, seed, folder, name, reference=None):
    start = time.monotonic()
    initial = env.reset(seed=seed)
    names = tuple(env.scene.arm.joint_names)
    order = [names.index(j) for j in (*task.embodiment.arm.arm_joints,*task.embodiment.gripper.joints)]
    if sorted(order) != list(range(9)):
        raise ValueError("joint order")
    expert, inputs = None, None
    if reference is None:
        expert = task.expert(task)
    else:
        inputs = requested(name, reference["state"],reference["actual"])
    q, u, xyz = [], [], []
    success = False
    # All three replays get the same budget, including a half-second terminal hold.
    budget = env.max_steps if expert else min(env.max_steps, len(inputs)+60)
    for t in range(budget):
        a = expert.step(env.scene) if expert else inputs[min(t,len(inputs)-1)]
        if a is None:
            break
        step = env.step(a)
        obs = step.obs
        state = canonical(obs.joint_pos, order)
        np.testing.assert_allclose(obs.state,state,atol=1e-6)
        q.append(state)
        u.append(canonical(obs.raw.action,order))
        xyz.append(np.array(obs.ee_pos, copy=True))
        success = bool(step.success)
        if success or step.truncated:
            break
    arrays = dict(state=np.stack(q), actual=np.stack(u), ee=np.stack(xyz),
                  initial=np.asarray(initial.state).copy())
    if inputs is not None:
        arrays["requested"] = inputs
    result = dict(kind=name, seed=seed, success=success, steps=len(q),
                  seconds=round(time.monotonic()-start,2))
    if reference is None:
        result["label_gap"] = summarize_error(arrays["state"][1::2], arrays["actual"][1::2])
    else:
        n = min(len(reference["state"]),len(q))
        result.update(matched_ticks=n, initial_max_abs=float(abs(arrays['initial']-reference['initial']).max()),
                      tracking=summarize_error(arrays["state"][:n],reference["state"][:n]),
                      applied=summarize_error(arrays["actual"][:n],reference["actual"][:n]),
                      ee_rmse_mm=float(1000*np.sqrt(np.mean(np.sum(
                          (arrays['ee'][:n].astype('d')-reference['ee'][:n])**2, axis=1)))))
    with (folder/(name+".npz")).open("xb") as f:
        np.savez_compressed(f,**arrays)
    with (folder/(name+".json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("D03",folder.name,result,flush=True)
    return result,arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    p.add_argument("--seeds",nargs="+",type=int,default=[7100,7101,7102])
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or any(not 7000 <= s < 8000 for s in a.seeds):
        p.error("unique development seeds in [7000,8000) required")
    a.out.mkdir(parents=True,exist_ok=False)
    lock = dict(dt=1/120, seeds=a.seeds, tasks=a.tasks, replays=REPLAYS,terminal_hold_ticks=60,
                source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                simulation=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    (a.out/'manifest.json').write_text(json.dumps(lock,indent=2))
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    output = []
    with sim.launch(dt=1/120) as sim_cfg:
        for task_id in a.tasks:
            task = resolve_task(task_id,sensor="gsmini")
            sim.require_tactile_worker(task.actors,tactile_worker=True)
            with sim.Env(task,sim_cfg,evaluate_success=True) as env:
                for seed in a.seeds:
                    folder = a.out/f"{task_id}_{seed}"
                    folder.mkdir()
                    row,ref = rollout(env,task,seed,folder,"expert")
                    rows = [row]
                    for kind in (REPLAYS if seed % 2 == 0 else REPLAYS[::-1]):
                        result,_ = rollout(env,task,seed,folder,kind,ref)
                        rows.append(result)
                    output.append(dict(task=task_id,seed=seed,rollouts=rows))
                    (folder/'pair.json').write_text(json.dumps(output[-1],indent=2,allow_nan=False))
        (a.out/'complete.json').write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
