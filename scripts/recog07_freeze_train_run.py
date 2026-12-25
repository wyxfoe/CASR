"""Single-key CUDA executor. Only a controller grant can enter the optimization loop."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

import openvitac_fm as fm
import recog07_freeze_common as common
import recog07_freeze_dispatch as dispatch
import recog07_freeze_train as native
import recog07_freeze_train_cache as cache
import recog07_freeze_train_data as data
import recog07_freeze_train_resume as recovery
from recog07_freeze_common import PROJECT, TASK, require
from recog07_freeze_train import BATCH, STEPS, tensor_hashes
from recog07_freeze_train_data import NTRAIN, NVAL, array_sha, atomic, publish, read, sha


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_bank(run, window, dev):
    """Allocate train/validation once in manifest order. Never read stored alternative views."""
    folder = run/"train/features"
    p,m,v = cache.manifests(folder,window)
    feature = native.feature_identity(folder,window)
    _,rows = data.catalog(run.parent)
    old = data.legacy(run.parent,rows)
    require(p["rows"] == [dict(r,native_sha256=old["files"][f"{r['seed']}.npz"]) for r in rows]
            and p["sensor"] == old["files"]["sensor.npz"] and p["ae"] == old["ae"]
            and p["jepa"] == old["jepa"] and p["encoding"] == old["encoding"]
            and sha(fm.ROOT/"runs/tactile_ae_v3.pt") == p["ae"]
            and cache.jepa_sha() == p["jepa"], "unexpected encoder, training order or source")
    n = NTRAIN+NVAL
    ids = np.empty((n,2),dtype="<i8")
    y = np.empty((n,16,8),dtype=np.float32)
    q = np.empty((n,9),dtype=np.float32)
    video = torch.empty(n,64,1024,dtype=torch.float16,device=dev)
    touch = torch.empty(n,16,512,dtype=torch.float16,device=dev)
    cursor = 0
    for row in rows:
        seed = str(row["seed"])
        x = cache.read_episode(folder,window,row,{"shared":m["shared"][seed],window:v["video"][seed]})
        sl = slice(cursor,cursor+row["count"])
        ids[sl,0],ids[sl,1] = row["seed"],np.arange(row["count"])
        q[sl],y[sl] = x["q"],x["y"]
        video[sl].copy_(torch.from_numpy(x["video"]))
        touch[sl].copy_(torch.from_numpy(x["touch"]))
        cursor += row["count"]
    require(cursor == n and array_sha(ids[:NTRAIN]) == m["train_ids"]
            and array_sha(ids[NTRAIN:]) == native.VAL_IDS and array_sha(y[NTRAIN:]) == native.VAL_TARGET,
            "row or label mismatch")
    norm = {k:torch.from_numpy(v).to(dev) for k,v in cache.load_stats(folder).items()}
    raw = torch.from_numpy(common.condition(q)).to(dev)
    cond = common.normalize(raw,norm)
    target = (torch.from_numpy(y[:NTRAIN]).to(dev)-norm["ym"])/norm["ys"]
    return dict(q=raw,cond=cond,target=target,video=video,touch=touch,norm=norm,ids=ids,y=y),feature


def make_plan(grant, features, model):
    cfg = native.config(grant["window"],grant["mode"])
    init = tensor_hashes(model.state_dict())
    return dict(config=cfg,config_sha256=fm.digest(cfg),git=grant["git"],grant_id=grant["grant_id"],
                grant_sha256=os.environ["CASR_GRANT_SHA256"],fixed=grant["fixed"],
                preflight_sha256=grant["preflight_sha256"],source_sha256=native.source_hashes(),
                params=sum(p.numel() for p in model.parameters()),seed=0,
                init_sha256=native.state_hash(model),initial_tensors=init,
                device=torch.cuda.get_device_name(0),gpu=grant["gpu"],torch=str(torch.__version__),
                sampling="native CUDA generators 1000/2000/3000 for indices, epsilon, tau",
                stream_hash="indices raw int64 LE; epsilon and tau each SHA256(previous digest + FP32 LE), zero IV",
                inference="4 paired window_seed draws, 10 midpoint steps, native inputs only",
                **features)


def receipt(out, grant, *, error=None):
    doc = {k:grant[k] for k in (*dispatch.IDENTITY,"project","task")}
    hashes = native.file_hashes(out)
    doc.update(consumed=True,sha256=hashes,policy_sha256=hashes.get("policy.pt"),finished=dispatch.now())
    if error is not None:
        doc["error"] = f"{type(error).__name__}: {error}"
        publish(out/"failed.json",doc)
        return
    tag,progress = recovery.boundary(out)
    plan = read(out/"manifest.json")
    require(tag["step"] == STEPS and tag["streams"]["order_sha256"] == native.ORDER_SHA,
            "wrong terminal exposure")
    doc.update(steps=tag["step"],optimizer_steps=tag["step"],active=tag["active"],
               init_sha256=plan["init_sha256"],config_sha256=plan["config_sha256"],
               stats_sha256=plan["stats_sha256"],cache_sha256=plan["cache_sha256"],
               windows=STEPS*BATCH,seconds=progress[-1]["seconds"],**tag["streams"])
    publish(out/"completed.json",doc)


def optimize(out, plan, model, bank, opt, streams, seen, progress, stop):
    model.train()
    start = time.monotonic()
    elapsed = progress[-1]["seconds"] if progress else 0.
    acc = torch.zeros((),device=bank["q"].device)
    device = acc.device
    first = seen.step+1
    for step in range(first,STEPS+1):
        if step == first:
            recovery.arm(out,step-1)
        opt.param_groups[0]["lr"] = recovery.lr(step)
        ix = torch.randint(NTRAIN,(BATCH,),generator=streams[0],device=device)
        eps = torch.randn(BATCH,16,8,generator=streams[1],device=device)
        tau = torch.rand(BATCH,generator=streams[2],device=device)
        seen.append(ix,eps,tau)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            flow = native.readout(model,bank["touch"][ix].float(),bank["video"][ix])
            value = fm.loss(flow,bank["cond"][ix],bank["target"][ix],eps,tau)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        acc += value.detach()
        if step % 500 == 0 or stop:
            row = dict(first_step=first,step=step,loss=acc.item()/(step-first+1),lr=recovery.lr(step),
                       seconds=elapsed+time.monotonic()-start,streams=seen.summary())
            progress.append(row)
            recovery.save(out,plan,model,opt,bank["norm"],streams,seen,progress)
            print("CHECKPOINT",row,flush=True)
            if stop and step < STEPS:
                print("PAUSED",step,stop,sha(out/"checkpoint.json"),flush=True)
                return False
            acc.zero_()
            first = step+1
    return True


def finish(out, plan, model, bank, seen):
    require(seen.step == STEPS and seen.summary()["order_sha256"] == native.ORDER_SHA,
            "terminal index stream differs from seed-zero native run")
    tag,_ = recovery.boundary(out)
    require(tag["step"] == STEPS and seen.summary() == tag["streams"], "incomplete final checkpoint")
    weights = {k:x.detach().cpu() for k,x in model.state_dict().items()}
    require(all(torch.isfinite(x).all() for x in weights.values()), "nonfinite weights")
    native.write_tensor_file(out/"policy.pt",dict(state_dict=weights,plan=plan,step=STEPS,
                             normalization={k:x.cpu() for k,x in bank["norm"].items()}))
    result = native.validate_native(model,bank,out)
    print("NATIVE",result["joint"],result["gripper"],flush=True)


def execute(run, window, mode, grant, resume=None):
    run,grant = Path(run).resolve(),Path(grant).resolve()
    key = dispatch.key(window,mode)
    out = dispatch.result_dir(run,window,mode)
    require(run.name == PROJECT, "wrong project")
    with exclusive(run/"train"/"locks"/(key+".lock")):
        if resume is None:
            g = dispatch.authorize(grant,run,window,mode)
            require(not out.exists(),"occupied model key")
        else:
            g = recovery.continuation(grant,run,window,mode,resume,out)
        require(os.environ["CUDA_VISIBLE_DEVICES"] == g["gpu"] and torch.cuda.device_count() == 1
                and torch.cuda.is_bf16_supported(), "unleased device")
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        dev = torch.device("cuda:0")
        bank,features = load_bank(run,window,dev)
        if resume is None:
            model = native.initialized(mode,dev)
            plan = make_plan(g,features,model)
        else:
            plan = read(out/"manifest.json")
            require(plan["grant_id"] == g["grant_id"] and plan["grant_sha256"] == sha(grant)
                    and plan["fixed"] == g["fixed"] and plan["gpu"] == g["gpu"]
                    and plan["torch"] == str(torch.__version__), "resume environment drift")
            model = native.build_readout(mode,9,dev)
            native.check_model(model,mode)
        native.check_plan(plan,window,mode,features)
        opt = torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
        streams = recovery.generators(dev)
        seen = recovery.Exposure()
        stop = []
        for sig in (signal.SIGUSR1,signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda signum,frame:stop.append(signum))
        if resume is not None:
            progress = recovery.restore(out,plan,model,opt,bank["norm"],streams,seen)
        else:
            require(not stop,"interrupted before training")
            require(dispatch.consume(grant,run,window,mode) == g, "changed grant")
            out.mkdir(exist_ok=False,parents=True)
            progress = []
        try:
            if resume is None:
                publish(out/"manifest.json",plan)
                with atomic(out/"stats.npz") as f:
                    f.write((run/"train/features/stats.npz").read_bytes())
                require(sha(out/"stats.npz") == plan["stats_sha256"],"changed normalization")
            print("TRAIN",key,g["grant_id"],seen.step,plan["init_sha256"],flush=True)
            if optimize(out,plan,model,bank,opt,streams,seen,progress,stop):
                finish(out,plan,model,bank,seen)
                receipt(out,g)
                print("COMPLETE",key,sha(out/"completed.json"),flush=True)
                return
        except BaseException as error:
            if not (out/"completed.json").exists():
                receipt(out,g,error=error)
            raise
        # A controlled pause is neither a new grant nor a terminal failure.
        raise SystemExit(75)
