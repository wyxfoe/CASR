"""Native adaptive planning from raw frames, with a paired validation gate.

One worker serves one platform. Inference never advances the simulator clock.
Hashes bind the exact model, scaling, encoders, noise, scene and executable.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import time
import traceback

import numpy as np
import torch

import adaptive_client as wire
from adaptive_plan import TM, UNI, TASKS, authorize, encoded, emit, read, require, sha
from adaptive_policy import make_policy, check_backbone, physical, keyed_noise, tensor_hashes
import adaptive_sensors as sensors
from scripts.casr_st.spec import DIRECT_TEMPORAL, PARENT, parent, SAMPLING, config, cache_root
from adaptive_timing import replay


class Worker:
    def __init__(self,run,task,device="cuda:0",cache=None):
        from tacloop.video_memory import VideoMemory
        from tacmind_features import jepa_sha
        self.run=Path(run)
        if DIRECT_TEMPORAL or self.run.name.startswith("table3_direct_temporal_"):
            from scripts.casr_direct_temporal.engine import active
            require(active(self.run) and task == TM and cache is None, "unexpected supplement worker")
        self.task=task
        self.device=torch.device(device)
        torch.set_float32_matmul_precision("high")
        self.folder=(Path(cache) if cache else self.run/"cache")/task
        self.meta=read(self.folder/"complete.json")
        self.bank_sha=sha(self.folder/"complete.json")
        require(task in (TM,UNI) and self.meta["task"]==task
                and sha(self.folder/"sensor.pt")==self.meta["sensor_sha256"]
                and jepa_sha()==self.meta["metadata"]["jepa"],"different calibration or JEPA")
        self.vm=VideoMemory(t_slots=2).eval().requires_grad_(False).to(self.device)
        self.net,self.rest,self.scale=sensors.load_sensor(self.folder/"sensor.pt",self.device)
        self.calibration=(self.meta["sensor_sha256"], self.meta["metadata"]["jepa"])
        self.loaded={}

    def select(self,mode,seed):
        plan=authorize(self.run,self.task,mode,seed)
        if mode in PARENT:
            self.folder = cache_root(self.run, mode) / self.task
            self.meta = read(self.folder/"complete.json")
            self.bank_sha = sha(self.folder/"complete.json")
            profile = read(self.run/"control/protocol.json")
            require(profile["banks"][SAMPLING[mode]] == self.bank_sha and
                    self.meta["split_sha256"] == profile["split_sha256"] and
                    self.meta["task"] == self.task and self.meta["sensor_sha256"] == sha(self.folder/"sensor.pt")
                    and self.calibration == (self.meta["sensor_sha256"], self.meta["metadata"]["jepa"]),
                    "deployment bank or calibration mismatch")
        folder=self.run/"train"/self.task/f"{mode}_s{seed}"
        done=read(folder/"completed.json")
        require(done["steps"]==done["optimizer_steps"]==8000 and
                done["cache_sha256"]==self.bank_sha and done["config_hash"]==plan["config_hash"]
                and (done["task"],done["mode"],done["seed"])==(self.task,mode,seed),
                "wrong policy receipt")
        self.mode=mode
        self.seed=seed
        self.weight=done["sha256"]["model.pt"]
        key=(mode,seed,self.weight)
        if key not in self.loaded:
            require(sha(folder/"model.pt")==self.weight,"model digest")
            payload=torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
            require((payload["task"],payload["mode"],payload["seed"],payload["step"])==
                    (self.task,mode,seed,8000) and payload["architecture"]=="adaptive_v1"
                    and payload["sensor_sha256"]==self.meta["sensor_sha256"]
                    and payload["config_hash"]==plan["config_hash"] and payload["cache_sha256"]==self.bank_sha
                    and payload["protocol_sha256"]==sha(self.run/"control/protocol.json")
                    and tensor_hashes(payload["norm"])==done["stats_sha256"], "checkpoint contract")
            root=Path(__file__).resolve().parents[1]
            if mode in PARENT:
                if DIRECT_TEMPORAL:
                    from scripts.casr_direct_temporal.gates import check_payload
                else:
                    from scripts.casr_st.gates import check_payload
                check_payload(self.run, mode, seed, plan, done, payload)
            for path,h in payload["source_sha256"].items():
                if path in ("scripts/train_policy.py","scripts/adaptive_policy.py","scripts/adaptive_sensors.py",
                            "tacloop/adaptive_readout.py","scripts/openvitac_fm.py","scripts/train_casr_crossed.py"):
                    require(sha(root/path)==h,"deployment source mismatch "+path)
            model=make_policy(mode,self.task,seed,self.device).eval()
            model.load_state_dict(payload["state_dict"],strict=True)
            check_backbone(model)
            norm={k:v.to(self.device) for k,v in payload["norm"].items()}
            self.loaded[key]=(model,norm)
        self.model,self.norm=self.loaded[key]
        return self.weight

    @torch.inference_mode()
    def plan(self,scene,t,packed):
        start=time.perf_counter()
        def cast(k):
            if DIRECT_TEMPORAL and self.mode == "D_CUR" and k == "rgb":
                # A single camera pair, even for direct in-process callers.
                now = torch.as_tensor(packed[k][-1:], device=self.device)
                return now.expand(17, -1, -1, -1, -1)[None]
            return torch.as_tensor(packed[k],device=self.device)[None]
        require(int(packed["length"])==min(t,31) and packed["state"].shape==((9,) if self.task==TM else (8,))
                and packed["state"].dtype==np.float32 and np.isfinite(packed["state"]).all(), "observation")
        state=cast("state")
        features=sensors.encode(self.vm,self.net,self.rest,self.scale,cast("rgb"),
                                None if parent(self.mode)=="V" else cast("touch"),cast("length"),mode=self.mode)
        noise=keyed_noise(self.task,scene,t,0)
        spans=[]
        def observe(record):
            default=torch.full_like(record["gh"],-1.)
            spans.append(torch.cat(tuple(record.get(k,default) for k in ("gf","gq","gh")),dim=-1))
        y=physical(self.model,self.norm,features,state,noise[None].to(self.device),observe)
        require(len(spans)==20,"integration calls")
        gates=torch.cat(spans).float().cpu().numpy()
        target=y[0].cpu().numpy().copy()
        if self.task==UNI:
            target[:,7]*=.04
        require(gates.shape==(20,16,3) and target.shape==(16,8) and
                np.isfinite(gates).all() and np.isfinite(target).all(),"nonfinite model reply")
        if DIRECT_TEMPORAL:
            require((gates[:, :, 1] == -1).all() and gates[:, :, ::2].min() >= 0
                    and gates[:, :, ::2].max() <= 1, "unexpected Direct gate trace")
        return dict(target=target,gates=gates,noise=noise.numpy(),latency_ms=1000*(time.perf_counter()-start))


def validate(worker,mode,seed):
    task=worker.task
    run=worker.run
    weight=worker.select(mode,seed)
    folder=run/"train"/task/f"{mode}_s{seed}"
    done=read(folder/"completed.json")
    p=folder/"predictions.npz"
    require(sha(p)==done["sha256"]["predictions.npz"] and
            sha(worker.folder/"replay.npz")==worker.meta["replay_sha256"],"missing replay provenance")
    rows=[]
    with np.load(p,allow_pickle=False) as z:
        ids,ref=z["ids"],z["pred"][0]
    if DIRECT_TEMPORAL:
        from scripts.casr_direct_temporal.engine.replay import inputs
        tapes = inputs(worker.folder/"replay.npz", task, mode)
    else:
        tapes = replay(worker.folder/"replay.npz",task)
    for episode,t,packet in tapes:
        i,=np.flatnonzero((ids==[episode,t]).all(1))
        result=worker.plan(episode,t,packet)
        pred=result["target"].copy()
        if task==UNI:
            pred[:,7]/=.04
        error=np.abs(pred-ref[i])
        # Independently regenerate raw-frame features and run without observers.
        from train_tacmind import noise
        from openvitac_fm import sample
        from adaptive_policy import velocity
        with torch.inference_mode():
            x={k:torch.as_tensor(v,device=worker.device)[None] for k,v in packet.items()}
            f=sensors.encode(worker.vm,worker.net,worker.rest,worker.scale,
                             x["rgb"],x["touch"],x["length"],mode=mode)
            eps=noise(0,"recog/07" if task==TM else "grasp_classify",episode,t)
            np.testing.assert_array_equal(result["noise"],eps.numpy())
            norm=worker.norm
            c=(x["state"]-norm["cm"])/norm["cs"]
            out=sample(velocity(worker.model,f),c,eps[None].to(worker.device),10)
            check=(out*norm["ys"]+norm["ym"])[0].cpu().numpy().copy()
        if task==UNI:
            check[:,7]*=.04
        np.testing.assert_array_equal(check,result["target"])
        ok=bool(error[:,:7].max()<=.005 and error[:,7].max()<=.05) if task==TM else bool(
            np.allclose(pred,ref[i],rtol=.01,atol=.005))
        rows.append(dict(episode=episode,t=t,arm_max_mrad=1000*float(error[:,:7].max()),
                         grip_max=float(error[:,7].max()),valid=ok,noise=wire.fingerprint(result["noise"]),
                         exact_singleton=True,target=wire.fingerprint(result["target"]),
                         latency_ms=result["latency_ms"]))
    extra={}
    if mode in PARENT:
        if DIRECT_TEMPORAL:
            from scripts.casr_direct_temporal.engine.replay import mixed
            extra["mixed"] = mixed(worker, mode, ids, ref, tapes)
        else:
            from scripts.casr_st.replay import mixed
            extra["mixed"]=mixed(worker,mode,ids,ref)
        extra.update(**config(mode),protocol_sha256=sha(run/"control/protocol.json"))
    return dict(task=task,mode=mode,seed=seed,checkpoint_sha256=weight,device=torch.cuda.get_device_name(),**extra,
                train_revision=done["git"],revision=os.environ["CASR_GIT_REVISION"],
                bank_sha256=worker.bank_sha,rows=rows,valid=all(r["valid"] for r in rows))


def check_file(run,task,mode,seed):
    return run/"control"/f"deploy_{task}_{mode}_s{seed}.json"


def handshake(worker,request):
    task,mode,seed,scene=(request[k] for k in ("task","mode","seed","scene"))
    require(worker.task==task,"service/task mismatch")
    authorize(worker.run,task,mode,seed,scene)
    release=read(check_file(worker.run,task,mode,seed))
    weight=worker.select(mode,seed)
    require(release["valid"] and release["checkpoint_sha256"]==weight
            and release["bank_sha256"]==worker.bank_sha and release["device"]==torch.cuda.get_device_name(),
            "unvalidated deployment")
    if mode in PARENT:
        if DIRECT_TEMPORAL:
            from scripts.casr_direct_temporal.gates import check_release
        else:
            from scripts.casr_st.gates import check_release
        check_release(worker.run,mode,seed,release)
        require(release["revision"] == os.environ["CASR_GIT_REVISION"], "different worker revision")
    return dict(task=task,mode=mode,seed=seed,scene=scene,checkpoint_sha256=weight,
                revision=os.environ["CASR_GIT_REVISION"],
                **(dict(**config(mode),bank_sha256=worker.bank_sha) if mode in PARENT else {}))


def service(worker,path):
    require(not path.exists() and len(str(path).encode())<106,"private path already exists or is too long")
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    server.bind(str(path))
    path.chmod(0o600)
    server.listen(2)
    server.settimeout(2)
    print("SERVICE_READY",path,flush=True)
    try:
        while not path.with_suffix(".stop").exists():
            try:
                conn,_=server.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(600)
                try:
                    request,_=wire.read(conn)
                    require(request["op"]=="select","missing identity")
                    info=handshake(worker,request)
                    print("SELECT",json.dumps(info),flush=True)
                    wire.write(conn,info)
                    previous={}
                    next_t=0
                    while True:
                        wait=time.perf_counter()
                        meta,arrays=wire.read(conn)
                        heard=time.perf_counter()
                        require(meta["op"]=="plan" and meta["t"]==next_t, "invalid plan order")
                        packet,previous=wire.decode_packet(meta,arrays,info["mode"],previous)
                        result=worker.plan(info["scene"],next_t,packet)
                        ms=result.pop("latency_ms")
                        wire.write(conn,dict(t=next_t,latency_ms=ms,checksum={
                            k:wire.fingerprint(v) for k,v in result.items()}),**result)
                        print("PLAN",next_t,round(ms,3),round((heard-wait)*1000,3),len(meta["new"]),
                              wire.fingerprint(result["target"]),flush=True)
                        next_t+=4 if worker.task==TM else 8
                except EOFError:
                    pass
                except Exception as exc:
                    traceback.print_exc()
                    try:
                        wire.write(conn,{"error":str(exc)})
                    except OSError:
                        pass
    finally:
        server.close()
        path.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--task",choices=(TM,UNI),required=True)
    p.add_argument("--socket",type=Path)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--check",nargs="+")
    args=p.parse_args()
    if DIRECT_TEMPORAL:
        from scripts.casr_direct_temporal.engine import execution
        execution(args.run, args.task)
        require(torch.cuda.device_count() == 1, "requires one leased device")
        if args.check:
            require(len(set(args.check)) == len(args.check) and set(args.check) <= set(PARENT)
                    and args.seed in range(3), "outside deployment grid")
            for m in args.check:
                authorize(args.run, args.task, m, args.seed)
                require(not check_file(args.run, args.task, m, args.seed).exists(),
                        "already validated deployment")
    w=Worker(args.run,args.task)
    if args.check:
        for mode in args.check:
            receipt=validate(w,mode,args.seed)
            emit(Path(os.environ["CASR_LEASE"])/(mode+".json"),encoded(receipt))
            print("PREFLIGHT",json.dumps(receipt),flush=True)
            require(receipt["valid"],"deployment gate failed")
            if DIRECT_TEMPORAL:
                from scripts.casr_direct_temporal.gates import check_release
                check_release(args.run, mode, args.seed, receipt)
            emit(check_file(args.run,args.task,mode,args.seed),encoded(receipt))
    if args.socket:
        service(w,args.socket)


if __name__=="__main__":
    main()
