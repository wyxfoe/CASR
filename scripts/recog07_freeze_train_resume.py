"""Durable training boundaries. No replay is allowed after an uncommitted update."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

import recog07_freeze_dispatch as dispatch
from recog07_freeze_train import BATCH, STEPS, STREAMS, tensor_hashes, write_tensor_file
from recog07_freeze_train_data import NTRAIN, atomic, publish, read, require, sha


def lr(step):
    require(type(step) is int and 1 <= step <= STEPS, "invalid optimizer step")
    frac = max(0,(step-250)/(STEPS-250))
    return 2e-4 * min(1,step/250) * (.05+.95*(1+math.cos(math.pi*frac))/2)


def schedule(step):
    return dict(step=step, lr=lr(step), total=STEPS, warmup=250, floor=.05,
                next_lr=None if step == STEPS else lr(step+1))


def generators(device):
    return [torch.Generator(device=device).manual_seed(s) for s in STREAMS]


def rng_state(streams):
    name,keys,pos,gauss,cached = np.random.get_state()
    return dict(python=random.getstate(),numpy=(name,keys.tolist(),pos,gauss,cached),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if streams[0].device.type == "cuda" else None,
                independent=[s.get_state() for s in streams])


def restore_rng(saved, streams):
    require(len(saved["independent"]) == len(streams) == 3 and
            (saved["cuda"] is not None) == (streams[0].device.type == "cuda"), "missing RNG")
    random.setstate(saved["python"])
    name,keys,pos,gauss,cached = saved["numpy"]
    np.random.set_state((name,np.array(keys,dtype=np.uint32),pos,gauss,cached))
    torch.set_rng_state(saved["torch"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"])
    for s, state in zip(streams,saved["independent"]):
        s.set_state(state)


class Exposure:
    """Retain the exact index stream and resumable per-step hashes of FP32 eps and tau."""
    def __init__(self):
        self.order = np.empty((STEPS,BATCH),dtype="<i8")
        self.step = 0
        self.chain = {"noise":bytes(32),"tau":bytes(32)}

    def append(self, ix, eps, tau):
        require(self.step < STEPS and ix.shape == (BATCH,) and eps.shape == (BATCH,16,8)
                and tau.shape == (BATCH,) and ix.dtype == torch.int64
                and eps.dtype == tau.dtype == torch.float32, "training draws")
        self.order[self.step] = ix.cpu().numpy()
        for name,x in (("noise",eps),("tau",tau)):
            self.chain[name] = hashlib.sha256(self.chain[name]+x.cpu().numpy().astype("<f4",copy=False).tobytes()).digest()
        self.step += 1

    def summary(self):
        return dict(order_sha256=hashlib.sha256(self.order[:self.step].tobytes()).hexdigest(),
                    noise_sha256=self.chain["noise"].hex(),tau_sha256=self.chain["tau"].hex())

    def restore(self, step, order, summary):
        require(order.shape == (step,BATCH) and order.dtype == torch.int64
                and 0 <= order.min() and order.max() < NTRAIN, "invalid saved sample order")
        self.order[:step] = order.numpy()
        self.step = step
        for k in self.chain:
            require(dispatch.valid_hash(summary[k+"_sha256"]), "stream checksum")
            self.chain[k] = bytes.fromhex(summary[k+"_sha256"])
        require(self.summary() == summary,"sample order checksum")


def check_optimizer(opt, step):
    require(len(opt.param_groups) == 1 and bool(opt.state), "incomplete optimizer")
    group = opt.param_groups[0]
    require(group["lr"] == lr(step) and group["weight_decay"] == .01 and group["fused"] is True
            and group["betas"] == (.9,.999) and group["eps"] == 1e-8, "changed AdamW settings")
    counters = torch.stack([s["step"] for s in opt.state.values()]).cpu()
    require(bool((counters == step).all()), "inconsistent optimizer counters")
    for p,s in opt.state.items():
        require(s.keys() == {"step","exp_avg","exp_avg_sq"} and p.shape == s["exp_avg"].shape
                == s["exp_avg_sq"].shape, "incomplete optimizer state")
    return len(opt.state)


def arm(out, step):
    """Written before the next interval. A crash beyond a boundary permanently disallows rollback."""
    require(0 <= step < STEPS, "budget exhausted")
    publish(out/"interval.json",dict(next_step=step+1,pid=os.getpid(),time_ns=time.time_ns()),
            replace=step > 0)


def save(out, plan, model, opt, norm, streams, seen, progress):
    step = seen.step
    require(progress[-1]["step"] == step and read(out/"interval.json")["next_step"] ==
            progress[-1]["first_step"], "untracked optimizer update")
    active = check_optimizer(opt,step)
    require(active == sum(p.grad is not None for p in model.parameters())
            and all(p in opt.state for p in model["memory"].trainable_parameters()),
            "missing trained projection or optimizer state")
    summary = seen.summary()
    state = dict(plan=plan, state_dict=model.state_dict(), optimizer=opt.state_dict(), step=step,
                 scheduler=schedule(step), normalization=norm, rng=rng_state(streams),
                 indices=torch.from_numpy(seen.order[:step]), streams=summary, active=active)
    write_tensor_file(out/"checkpoint.pt",state,replace=True)
    with atomic(out/"progress.jsonl",replace=True) as f:
        for entry in progress:
            f.write((json.dumps(entry,sort_keys=True,allow_nan=False)+"\n").encode())
    tag = dict(step=step, active=active, streams=summary, scheduler=schedule(step),
               sha256={k:sha(out/k) for k in ("manifest.json","stats.npz","checkpoint.pt",
                                             "progress.jsonl","interval.json")})
    publish(out/"checkpoint.json",tag,replace=True)
    return tag


def boundary(out):
    tag = read(out/"checkpoint.json")
    step = tag["step"]
    require(tag["scheduler"] == schedule(step) and set(tag["sha256"]) ==
            {"manifest.json","stats.npz","checkpoint.pt","progress.jsonl","interval.json"}
            and all(sha(out/k) == h for k,h in tag["sha256"].items()),
            "incomplete checkpoint or later attempted update")
    progress = [json.loads(line) for line in (out/"progress.jsonl").read_text().splitlines()]
    prev = 0
    for entry in progress:
        require(entry["first_step"] == prev+1 and entry["step"] >= entry["first_step"]
                and entry["lr"] == lr(entry["step"]) and math.isfinite(entry["loss"]),
                "duplicated or missing steps")
        prev = entry["step"]
    require(prev == step and progress[-1]["streams"] == tag["streams"]
            and read(out/"interval.json")["next_step"] == progress[-1]["first_step"], "checkpoint progress drift")
    return tag,progress


def restore(out, plan, model, opt, norm, streams, seen):
    tag, progress = boundary(out)
    saved = torch.load(out/"checkpoint.pt",map_location="cpu",weights_only=True)
    step = saved["step"]
    require(saved["plan"] == plan and saved["scheduler"] == tag["scheduler"] == schedule(step)
            and step == tag["step"] and saved["streams"] == tag["streams"]
            and tensor_hashes(saved["normalization"]) == tensor_hashes(norm), "resume identity mismatch")
    model.load_state_dict(saved["state_dict"],strict=True)
    opt.load_state_dict(saved["optimizer"])
    require(check_optimizer(opt,step) == saved["active"] == tag["active"]
            and all(p in opt.state for p in model["memory"].trainable_parameters()),"optimizer state lost")
    seen.restore(step,saved["indices"],saved["streams"])
    restore_rng(saved["rng"],streams)
    return progress


def continuation(grant, run, window, mode, token, out):
    """Require the matching start and a fresh one-use controller release for this exact boundary."""
    g = read(grant)
    control = run/"control"
    key = dispatch.check_grant(g,run,window,mode,None,None)
    require(Path(grant).resolve() == (control/"grants"/(g["grant_id"]+".json")).resolve()
            and sha(grant) == os.environ["CASR_GRANT_SHA256"], "unbound original grant")
    start = read(control/"starts"/(key+".json"))
    require(all(start[k] == v for k,v in g.items()) and start["grant_sha256"] == sha(grant)
            and not any((out/k).exists() for k in ("failed.json","completed.json","policy.pt",
                                                    "val.npz","eval_val.json","metrics_dim.json")),
            "terminal or unauthorized continuation")
    tag,_ = boundary(out)
    release = read(token)
    rid = release["resume_id"]
    require(dispatch.valid_hash(rid,32) and Path(token).resolve() ==
            (control/"resumes"/(rid+".json")).resolve()
            and sha(token) == os.environ["CASR_RESUME_SHA256"] and release["grant_id"] == g["grant_id"]
            and release["step"] == tag["step"] and release["checkpoint_sha256"] == sha(out/"checkpoint.json")
            and release["issued"] <= time.time() <= release["expires"]
            and 0 < release["expires"]-release["issued"] <= 7200, "unbound resume token")
    publish(out/"resumes"/(rid+".json"),release)
    return g
