"""TacMind nominal development scenes with a remote, native pi0.5 checkpoint."""
from collections import deque
import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from casr_stdio import Channel
from eval_tacmind import resolve,validate,write
from tacmind_rollout import CAMERAS,PREFIX,SEEDS,TASKS,checksum,read,receive,require,send

WEIGHT = "checkpoints/tacmind/run/8000/model.safetensors"


def reference(root,task,output,mode="pi05",group="pi01dev"):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from tacloop.datasets.tacmind import TacMindDataset,_h264_rows
    path = root/"policy"/group/task/(mode+"_s0")
    rgb = mode in ("act","diffusion")
    key = "model.safetensors" if rgb else WEIGHT
    m = read(path/"manifest.json")
    info = read(path/"completed.json")["sha256"]
    official = root/"hdf5"/task
    table = read(official/"verified.json")
    name = table["split"]["val"][0]
    require(table["split_sha256"]==m["split_sha256"] and info["val.npz"]==checksum(path/"val.npz")
            and info[key]==(checksum(path/key) if rgb else (path/"weights.sha256").read_text().strip()),
            "incorrect external artifacts")
    ds = TacMindDataset(official/"episodes",cam_size=None)
    with ds.open_episode(name) as ep,np.load(path/"val.npz") as z:
        require(z["ids"][0].tolist()==[int(name.split("/")[-1]),0],"different validation row")
        if rgb:
            require(m["task"]==task and m["policy"]==mode and m["seed"]==0,"wrong model")
            np.testing.assert_array_equal(z["target"][0],ep.action(slice(0,PREFIX)))
        expected = dict(key=z["ids"][0],target=z["singleton"] if rgb else z["native"][0,0],
                        digest=np.frombuffer(bytes.fromhex(info[key]),dtype="u1"),
                        split_hash=np.frombuffer(bytes.fromhex(m["split_sha256"]),dtype="u1"),
                        state=ep.proprio(slice(0,1))[0],
                        **{k:_h264_rows(ep.demo["obs"][k],slice(0,1))[0] for k in CAMERAS})
    if output.exists():
        with np.load(output) as old:
            for k,v in expected.items():
                np.testing.assert_array_equal(old[k],v)
    else:
        with output.open("xb") as f:
            np.savez(f,**expected)


def preflight(ch,task,file,root):
    ready = receive(ch)
    require(int(ready["task"])==TASKS.index(task),"wrong task")
    with np.load(file) as f:
        packet = dict(f)
    sha = packet.pop("digest").tobytes().hex()
    require(sha==ready["digest"].tobytes().hex() and
            packet.pop("split_hash").tobytes().hex()==read(root/"hdf5"/task/"verified.json")["split_sha256"],
            "wrong split or worker checkpoint")
    expected = packet.pop("target")
    send(ch,**packet)
    target = receive(ch)["target"]
    if expected.ndim==2:
        require(target.shape==expected.shape==(PREFIX,8),"incorrect external prefix")
        np.testing.assert_allclose(target,expected,atol=2e-5,rtol=1e-5)
    else:
        np.testing.assert_allclose(target,expected,atol=.02,rtol=.01)
    print("VERIFIED",task,"first validation row",np.abs(target-expected).max(),flush=True)
    return sha


class PiRunner:
    views = ()
    tactile_views = CAMERAS  # Raw byte interface in the native evaluator, no tactile inputs.
    needs_observation = True

    def __init__(self,ch,mode="pi05"):
        self.mode = mode
        self.ch,self.seeds = ch,iter(SEEDS)
        self.latencies,self.rows = [],[]

    def reset(self):
        self.seed,self.t,self.pending = next(self.seeds),0,deque()
        self.previous = None

    def select_action(self,observation):
        import torch
        q = observation["observation.state"].detach().cpu().numpy().astype("f")
        if self.mode=="diffusion" and self.t%PREFIX==PREFIX-1:
            self.previous = dict(state=q.copy(),**{k:observation["observation.images."+k].detach().cpu().numpy().copy()
                                                   for k in CAMERAS})
        if not self.pending:
            start = time.perf_counter()
            images = {k:observation["observation.images."+k].detach().cpu().numpy() for k in CAMERAS}
            obs = dict(state=q,**images)
            if self.mode=="diffusion" and self.t:
                require(self.previous is not None,"no t-1 history")
                obs = {k:np.stack([self.previous[k],v]) for k,v in obs.items()}
            send(self.ch,key=np.asarray([self.seed,self.t]),**obs)
            target = receive(self.ch)["target"]
            require(target.shape==((16 if self.mode=="pi05" else PREFIX),8)
                    and np.isfinite(target).all(),"bad policy reply")
            self.latencies.append(1000*(time.perf_counter()-start))
            self.pending.extend(target[:PREFIX])
        action = self.pending.popleft().copy()
        self.rows.append((self.seed,self.t,q,action))
        self.t += 1
        return torch.from_numpy(action[None])


def run(args,ch,weights,launcher):
    from benchmark.backends.gsmini.execution import simulation_app
    from benchmark.learning.evaluation import evaluate
    from benchmark.scene.perturbations import EvalPerturbationSpec
    task = args.task
    metadata,schedule = resolve(args.root,task)
    mode = args.mode
    write(args.out/"plan.json",{task:dict(**schedule,alignment=metadata["recording_alignment"],models=[mode])})
    path = args.out/task/mode
    path.mkdir(parents=True,exist_ok=False)
    runner = PiRunner(ch,mode)
    opts = SimpleNamespace(**schedule,device=args.device,policy_type="casr",video_mode="none",
                           perturbation=EvalPerturbationSpec(),output_dir=path)
    config = dict(replan_every_steps=PREFIX,model=mode,train_seed=0,checkpoint_sha256=weights,
                  development_only=True,remote_inference=True)
    job = SimpleNamespace(task_metadata=metadata,dataset=args.root/"hdf5"/task,checkpoint="sha256:"+weights,
                          saved_config={},policy=lambda args,spec:(runner,config))
    with simulation_app(launcher(args)) as app:
        print("TRIAL",task,mode,opts.seeds,flush=True)
        from tacmind_observer import watch
        from contextlib import nullcontext
        with watch(args.out,metadata,mode,[SEEDS[0]],runner) if args.trace else nullcontext():
            evaluate(app,opts,{},run=job)
        send(ch)
        calls = int(receive(ch)["replans"])
        result = path/"results.json"
        report = read(result)
        validate(report)
        require(calls==len(runner.latencies)==sum((e["steps"]+PREFIX-1)//PREFIX for e in report["episodes"]),
                "wrong number of model calls")
        write(path/"worker_ms.json",runner.latencies)
        keys = ("seed","t","state","requested")
        with (path/"commands.npz").open("xb") as f:
            np.savez_compressed(f,**{k:np.stack(v) for k,v in zip(keys,zip(*runner.rows))})
        row = dict(task=task,mode=mode,successes=report["successes"],result_sha256=checksum(result),
                   replans=calls,warm_p95_ms=float(np.percentile(runner.latencies[1:],95)),
                   trace=checksum(path/"commands.npz"))
        write(args.out/"complete.json",dict(preview=False,reports=[row],successes=report["successes"],
              episodes=len(SEEDS),weights=weights,transport="two authenticated SSH streams, inclusive latency"))


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--mode",choices=["pi05","act","diffusion"],default="pi05")
    p.add_argument("--group",default="pi01dev")
    if "--prepare" not in sys.argv and "--check" not in sys.argv:
        from benchmark.backends.gsmini.execution import load_app_launcher
        launcher = load_app_launcher()
        launcher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.prepare:
        return reference(args.root,args.task,args.reference,args.mode,args.group)
    ch = Channel(os.dup(3),os.dup(4))
    weights = preflight(ch,args.task,args.reference,args.root)
    if args.check:
        send(ch)
        require(int(receive(ch)["replans"])==0,"unexpected call")
        return
    args.enable_cameras = True
    run(args,ch,weights,launcher)


if __name__=="__main__":
    main()
