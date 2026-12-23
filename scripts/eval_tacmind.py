"""Use TacMind's native evaluation loop with the development-only CASR bridge."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace

import numpy as np

from tacmind_rollout import (MODES, PREFIX, SEEDS, TASKS, INSERTION, internal_run, CurrentFrameRunner, Runner, checksum, read, receive, require,
                             selected, send)


def resolve(root,task):
    from benchmark.contracts import ObservationActionSpec
    from benchmark.learning.evaluation import evaluation_schedule
    from benchmark.learning.provenance import read_recording_contracts,resolve_collection_task
    folder = root/"hdf5"/task
    cat = read(folder/"collection.json")
    v = read(folder/"verified.json")
    rows = selected(folder,task)[:80]
    paths = [folder/r["file"] for r in rows]
    for path,row in zip(paths,rows):
        require(path.stat().st_size==row["bytes"] and checksum(path)==row["sha256"],
                f"incorrect training source {path}")
    header,groups = read_recording_contracts(paths)
    spec = ObservationActionSpec.from_env_args(header).to_dict()
    require(json.loads(json.dumps(spec))==v["spec"] and spec["fps"]==20 and v["action_offset"]==0,
            "changed sensor or control contract")
    collection = dict(collection_index=0,suite=cat["suite"],task_id=cat["task_id"],
                      backend="gsmini",recording_contract=groups[0]["contract"],contract=spec,
                      alternate_recording_contracts=[g["contract"] for g in groups[1:]])
    lookup = {s:i for i,g in enumerate(groups) for s in g["sources"]}
    episodes = [dict(seed=r["seed"],frames=r["frames"],recording_version=lookup[str(path)])
                for path,r in zip(paths,rows)]
    data = dict(metadata=dict(**collection,episodes=episodes))
    metadata = resolve_collection_task(collection,data)
    training = {"training_provenance":{"dataset":data}}
    seeds,steps,catalog = evaluation_schedule(training,metadata,SEEDS[0],len(SEEDS))
    require(seeds==list(SEEDS) and steps==v["max_steps"] and
            metadata["recording_alignment"]["matching_control_and_camera_episodes"]==80,
            "unmatched schedule or camera calibration")
    return metadata,dict(suite=cat["suite"],task_id=cat["task_id"],collection_index=0,
                         seeds=seeds,seed_start=seeds[0],max_steps=steps,catalog_max_steps=catalog)


@contextmanager
def service(python,root,worker="tacmind_worker.py"):
    env = {k:v for k,v in os.environ.items() if k in
           ("HOME","CUDA_VISIBLE_DEVICES","TMPDIR","TACLOOP_JEPA_DIR","LANG","LC_ALL")}
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="3",
               MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONNOUSERSITE="1",
               PATH=str(python.parent)+":/usr/bin:/bin")
    with _pair() as (sock,child):
        command = [str(python),"-u",str(Path(__file__).with_name(worker)),
                   "--root",str(root),"--fd",str(child.fileno())]
        proc = subprocess.Popen(command,pass_fds=(child.fileno(),),env=env,cwd=root)
        child.close()
        sock.settimeout(360)
        try:
            require(int(receive(sock)["ready"])==1,"worker startup failed")
            yield sock
            send(sock)
            require(proc.wait(timeout=60)==0,"inference worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


@contextmanager
def _pair():
    a,b = socket.socketpair()
    with a,b:
        yield a,b


def validate(report, expected=SEEDS, *, look=None):
    rows = report["episodes"]
    require(report["score_complete"] and report["status"]=="completed"
            and report["episodes_completed"]==len(expected) and [e["seed"] for e in rows]==list(expected)
            and report["successes"]==sum(e["success"] for e in rows)
            and report["control_hz"]==20 and report["replan_hz"]==5,"incomplete development evaluation")
    if look is not None:
        require(look["enabled"] and len(look["kinds"]) == 1 and report["score_type"] == "robustness"
                and report["nominal_recording_alignment"]["matching_control_and_camera_episodes"] == 80,
                "unknown generalization protocol")
    for e in rows:
        matched = e["recording_alignment"]["matching_control_and_camera_episodes"]
        if look is not None:
            scene = e["perturbation"]
            require(all(k in scene and scene[k] == v for k, v in look.items()),
                    "incorrect official environment preset")
            require(bool(scene["agentview_orbit"]) == ("camera" in look["kinds"]) and
                    bool(scene["lighting_runtime"]) == ("lighting" in look["kinds"]),
                    "environment preset did not take effect")
        # An official camera preset changes calibration by design. The nominal
        # recordings must still all match, as must each non-camera episode.
        camera = look is not None and "camera" in look["kinds"]
        require(e["status"]=="completed" and e["steps"]>0
                and (matched==80 or (camera and matched==0))
                and e["success"]==bool(e["goal_status"]["success"]),"invalid scene or outcome")


def trial(app,sock,args,task,mode,metadata,schedule):
    from benchmark.learning.evaluation import evaluate
    from benchmark.scene.perturbations import EvalPerturbationSpec, catalog_robustness_looks
    preset = dict(catalog_robustness_looks())[args.look] if args.look else EvalPerturbationSpec()
    target = args.out/task/mode
    target.mkdir(parents=True,exist_ok=False)
    external = mode=="act_tactile"
    policy = args.root/"policy"/("act01" if external else internal_run(task))/task/(mode+"_s0")
    checkpoint = policy/("model.safetensors" if external else "policy.pt")
    sha = checksum(checkpoint)
    require(sha==read(policy/"completed.json")["sha256"][checkpoint.name]
            and read(policy/"manifest.json")["split_sha256"]==read(
                args.root/"hdf5"/task/"verified.json")["split_sha256"],"wrong checkpoint")
    opts = SimpleNamespace(**schedule,device=args.device,policy_type="casr",video_mode="none",
                           perturbation=preset,output_dir=target)
    runner = (CurrentFrameRunner if external else Runner)(sock,task,mode,opts.seeds)
    run = SimpleNamespace(task_metadata=metadata,dataset=args.root/"hdf5"/task,checkpoint=checkpoint,
                          saved_config={},policy=lambda args,spec:(runner,dict(replan_every_steps=PREFIX,
                          model=mode,train_seed=0,checkpoint_sha256=sha,development_only=True)))
    print("TRIAL",task,mode,opts.seeds,flush=True)
    from tacmind_observer import watch
    tap = watch(args.out,metadata,mode,args.video_seeds,runner) if args.trace else nullcontext()
    with tap:
        evaluate(app,opts,{},run=run)
    result = target/"results.json"
    report = read(result)
    validate(report,opts.seeds,look=preset.to_dict() if args.look else None)
    require(len(runner.latencies)==sum((e["steps"]+PREFIX-1)//PREFIX for e in report["episodes"]),
            "wrong number of policy calls")
    write(target/"worker_ms.json",runner.latencies)
    return dict(task=task,mode=mode,successes=report["successes"],result_sha256=checksum(result),
                replans=len(runner.latencies),warm_p95_ms=float(np.percentile(runner.latencies[1:],95)))


def write(path,payload):
    with path.open("x") as f:
        json.dump(payload,f,indent=2,allow_nan=False)


def main():
    from benchmark.backends.gsmini.execution import load_app_launcher,simulation_app
    from benchmark.scene.perturbations import catalog_robustness_looks
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worker",type=Path,required=True)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=INSERTION)
    p.add_argument("--modes",choices=(*MODES,"act_tactile","expert"),nargs="+",default=MODES)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--scene",type=int,choices=SEEDS)
    p.add_argument("--look", choices=tuple(dict(catalog_robustness_looks())),
                   help="single preset from the pinned benchmark environment, all development seeds")
    launcher = load_app_launcher()
    launcher.add_app_launcher_args(p)
    args = p.parse_args()
    require(not args.look or (args.scene is None and "expert" not in args.modes),
            "all common development scenes required for generalization")
    require(args.scene is None or args.trace,"single-scene runs are diagnostic only")
    require("expert" not in args.modes or (args.modes==["expert"] and args.scene is not None),
            "expert needs its own diagnostic scene")
    args.video_seeds = [args.scene if args.scene is not None else SEEDS[0]]
    external = "act_tactile" in args.modes
    require(not external or args.modes==["act_tactile"],"use an isolated external worker")
    args.enable_cameras = True
    resolved = {task:resolve(args.root,task) for task in args.tasks}
    if args.scene is not None:
        for _,schedule in resolved.values():
            schedule.update(seeds=[args.scene],seed_start=args.scene)
    plan = {task:dict(**schedule,alignment=m["recording_alignment"],models=args.modes)
            for task,(m,schedule) in resolved.items()}
    if args.look:
        for entry in plan.values():
            entry["look"] = args.look
            entry["preset"] = dict(catalog_robustness_looks())[args.look].to_dict()
    write(args.out/"plan.json",plan)
    print("PLAN",plan,flush=True)
    if args.preview:
        write(args.out/"complete.json",dict(preview=True,episodes=0))
        return
    results = []
    with simulation_app(launcher(args)) as app:
        if args.modes==["expert"]:
            from tacmind_observer import expert
            require(len(resolved)==1,"one expert recording per process")
            key = next(iter(resolved))
            row = expert(app,args.root,args.out,key,resolved[key][0],args.scene)
            write(args.out/"complete.json",dict(preview=False,reports=[row],episodes=1,
                                               successes=row["successes"],diagnostic=True))
            return
        with service(args.worker,args.root,"tacmind_act_worker.py" if external else "tacmind_worker.py") as sock:
            for task,(metadata,schedule) in resolved.items():
                for mode in args.modes:
                    results.append(trial(app,sock,args,task,mode,metadata,schedule))
        write(args.out/"complete.json",dict(preview=False,reports=results,
              episodes=len(results)*(1 if args.scene is not None else len(SEEDS)),
              successes=sum(r["successes"] for r in results),diagnostic=args.scene is not None))


if __name__=="__main__":
    main()
