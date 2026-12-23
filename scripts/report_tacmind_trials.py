"""Recheck complete development rollouts and official raw-to-applied command records."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from eval_tacmind import validate
from tacmind_rollout import INSERTION, RECOG, MODES, PREFIX, SEEDS, checksum, read, require, internal_run


def clipping(path,entry):
    info = entry["action_clipping"]
    size = info["clipped_steps"]
    require(0<=size<=entry["steps"],"impossible clipping count")
    result = {k:info[k] for k in ("clipped_steps","arm_steps","gripper_steps",
                                  "max_arm_excess_rad","max_gripper_excess")}
    if size==0:
        require(not any(result.values()),"inconsistent unclipped episode")
        return result
    file = path/f'seed{entry["seed"]:05d}_clipped_actions.npz'
    require(file.name==Path(info["file"]).name,"wrong clipping record")
    with np.load(file,allow_pickle=False) as z:
        index,raw,applied = z["steps"],z["raw_targets"],z["applied_targets"]
    require(index.shape==(size,) and 1<=index[0]<=index[-1]<=entry["steps"] and
            (np.diff(index)>0).all() and raw.shape==applied.shape==(size,8)
            and np.isfinite(raw).all() and np.isfinite(applied).all(),"bad command log")
    diff = np.abs(raw-applied)
    arm,grip = diff[:,:7].max(axis=-1),diff[:,7]
    require(((arm>0)|(grip>0)).all() and int((arm>0).sum())==result["arm_steps"] and
            int((grip>0).sum())==result["gripper_steps"] and
            float(arm.max())==result["max_arm_excess_rad"] and
            float(grip.max())==result["max_gripper_excess"],"raw clipping mismatch")
    result.update(sha256=checksum(file),first_clipped_step=int(index[0]))
    return result


def summarize_scenes(rows):
    require([r["seed"] for r in rows]==list(SEEDS),"unmatched scenes")
    total = sum(r["steps"] for r in rows)
    return dict(successes=sum(r["success"] for r in rows),n=len(rows),steps=total,
                termination=dict(Counter(r["reason"] for r in rows)),
                elapsed_seconds=sum(r["elapsed_seconds"] for r in rows),
                **{k:sum(r["clipping"][k] for r in rows)
                   for k in ("arm_steps","gripper_steps","clipped_steps")})


def read_trial(base,stamp,weights,task,mode,max_steps,aligned,*,preset=None):
    folder = base/task/mode
    result = folder/"results.json"
    require(checksum(result)==stamp["result_sha256"],"modified result")
    data = read(result)
    validate(data,look=preset)
    require(data["score_type"]==("robustness" if preset else "nominal") and data["development_only"] and
            data["replan_every_steps"]==PREFIX and data["model"]==mode
            and data["train_seed"]==0 and data["checkpoint_sha256"]==weights
            and stamp["successes"]==data["successes"],"unmatched policy")
    latencies = np.asarray(read(folder/"worker_ms.json"))
    episodes = []
    for e in data["episodes"]:
        require(0<e["steps"]<=max_steps and e["perturbation"]["enabled"]==bool(preset)
                and ((preset and "scale" in preset["kinds"]) or
                     e["recording_alignment"]["matching_task_definition_episodes"]==aligned),
                "incompatible preset")
        keys = ("seed","steps","success","reason","initialization_steps","simulation_seconds",
                "terminated","truncated","elapsed_seconds")
        episodes.append(dict(**{k:e[k] for k in keys},clipping=clipping(folder,e),
                             goal_status=e["goal_status"]))
    replans = sum((r["steps"]+PREFIX-1)//PREFIX for r in episodes)
    require(latencies.shape==(replans,) and stamp["replans"]==replans
            and np.isfinite(latencies).all() and (latencies>0).all(),"missing replan timing")
    warm = latencies[1:]
    p50,p95 = np.percentile(warm,[50,95])
    require(abs(p95-stamp["warm_p95_ms"])<1e-6,"modified inference times")
    return dict(checkpoint_sha256=weights,results_sha256=stamp["result_sha256"],
                episodes=episodes,totals=summarize_scenes(episodes),worker_ms=dict(
                    measured=replans,first=float(latencies[0]),p50_warm=float(p50),
                    p95_warm=float(p95),above_200ms_warm=int((warm>200).sum()))),data["success_contract"]


def task_report(root,run,task,*,modes=MODES,reference=None,look=None):
    reference = reference or internal_run(task)
    base = root/"l20"/run
    done = read(base/"complete.json")
    plan = read(base/"plan.json")[task]
    require(plan.get("look")==look and bool(plan.get("preset"))==bool(look),"mixed score types")
    verified = read(root/"hdf5"/task/"verified.json")
    aligned = plan["alignment"]["matching_task_definition_episodes"]
    require(plan["max_steps"]==verified["max_steps"] and verified["task"]==task and
            plan["alignment"]["matching_control_and_camera_episodes"]==80 and
            (task not in INSERTION or aligned==(80 if task=="precision/04" else 0)),
            "inconsistent official task schedule")
    require(not done["preview"] and plan["models"]==list(modes)
            and plan["seeds"]==list(SEEDS) and done["episodes"]==len(SEEDS)*len(modes)
            and len(done["reports"])==len(modes),"partial or preview run")
    trials = {}
    contract = None
    for row in done["reports"]:
        mode = row["mode"]
        require(mode in modes and mode not in trials and row["task"]==task,"wrong or repeated arm")
        source = root/"policy"/reference/task/(mode+"_s0")
        rgb = mode in ("act","diffusion") and reference.startswith("rgb")
        model = "model.safetensors" if rgb else {"pilot01":"policy.pt","caps01":"policy.pt","act01":"model.safetensors",
                 "pi01dev":"checkpoints/tacmind/run/8000/model.safetensors"}[reference]
        weights = read(source/"completed.json")["sha256"][model]
        if rgb or reference=="pi01dev":
            found = checksum(source/model) if rgb else (source/"weights.sha256").read_text().strip()
            require(found==weights==done["weights"],"remote checkpoint mismatch")
            trace = base/task/mode/"commands.npz"
            require(checksum(trace)==row["trace"],"changed command trace")
            with np.load(trace) as z:
                target = read(trace.parent/"results.json")
                ids = [(v["seed"],t) for v in target["episodes"] for t in range(v["steps"])]
                np.testing.assert_array_equal(np.column_stack((z["seed"],z["t"])),ids)
                require(z["state"].shape==(len(ids),9) and z["requested"].shape==(len(ids),8)
                        and np.isfinite(z["state"]).all() and np.isfinite(z["requested"]).all(),"bad trace")
        else:
            require(checksum(source/model)==weights,"unmatched model artifact")
        trials[mode],here = read_trial(base,row,weights,task,mode,plan["max_steps"],aligned,
                                       preset=plan.get("preset"))
        require(contract is None or contract==here,"different scoring rules")
        contract = here
    episodes = [r for t in trials.values() for r in t["episodes"]]
    require(done["successes"]==sum(r["success"] for r in episodes),"summary mismatch")
    totals = {k:sum(t["totals"][k] for t in trials.values())
              for k in ("n","successes","steps","arm_steps","gripper_steps","clipped_steps","elapsed_seconds")}
    totals["termination"] = dict(Counter(r["reason"] for r in episodes))
    paired = {str(seed):[mode for mode in modes if trials[mode]["episodes"][i]["success"]]
              for i,seed in enumerate(SEEDS)}
    return dict(plan=plan,source=run,success_contract=contract,trials=trials,
                paired_successes=paired,totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--runs",nargs=2,default=["d05precision01","d05dynamic01"])
    parser.add_argument("--recog",action="store_true",help="use the Recog 03 and 07 contracts")
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--act",action="store_true")
    group.add_argument("--pi05",action="store_true")
    group.add_argument("--rgb",choices=("act","diffusion"))
    parser.add_argument("--rgb-group",default="rgb01")
    a = parser.parse_args()
    extra = dict(reference="act01",modes=("act_tactile",)) if a.act else {}
    if a.pi05:
        extra = dict(reference="pi01dev",modes=("pi05",))
    if a.rgb:
        extra = dict(reference=a.rgb_group,modes=(a.rgb,))
    result = dict(scope="TacMind nominal development episodes only, common five scenes per task",
                  fixed_training_seed=0,score_source="benchmark.learning.evaluation.evaluate",
                  tasks={t:task_report(a.root,n,t,**extra) for t,n in zip(RECOG if a.recog else INSERTION,a.runs)})
    for task,report in result["tasks"].items():
        print(task,report["totals"])
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
