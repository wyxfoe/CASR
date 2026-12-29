"""Publish a complete update boundary before advancing the recovery pointer."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from recog07_freeze_train_data import atomic, publish
from vt_baselines.common import read, sha

from .protocol import STEPS, check


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, gaussian, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def check_steps(step, opt, sched):
    values = list(opt.state.values())
    check(len(values) == sum(len(g["params"]) for g in opt.param_groups)
          and {int(v["step"]) for v in values} == {step} and sched.last_epoch == step
          and all(g["lr"] == lr for g, lr in zip(opt.param_groups, sched.get_last_lr(), strict=True)),
          "inconsistent optimizer or scheduler steps")


def save_boundary(folder, identity, step, net, ema, opt, sched, generator, losses, log):
    check_steps(step, opt, sched)
    check(1 <= step <= STEPS and len(losses) == step and torch.isfinite(losses).all(), "loss history")
    device = next(net.parameters()).device
    data = dict(identity=identity, step=step, model=net.state_dict(), ema=ema.state_dict(),
                optimizer=opt.state_dict(), scheduler=sched.state_dict(), rng=rng_state(device),
                sampler=dict(cursor=step, after_order=generator.get_state()), losses=losses.cpu(), log=log)
    # The currently referenced file stays intact even if writing the next slot is interrupted.
    pointer = folder / "latest.json"
    previous = read(pointer) if pointer.exists() else None
    if previous:
        check(previous["identity"] == identity and previous["step"] < step, "checkpoint regression")
    slot = 1 - previous["slot"] if previous else 0
    path = folder / f"resume_{slot}.pt"
    with atomic(path, replace=True) as fp:
        torch.save(data, fp)
    publish(pointer, dict(identity=identity, step=step, slot=slot, sha256=sha(path)), replace=True)
    print("CHECKPOINT", step, flush=True)


def resume_boundary(folder, identity, net, ema, opt, sched, generator, losses):
    stamp = read(folder / "latest.json")
    check(stamp["identity"] == identity and stamp["slot"] in (0, 1), "foreign recovery state")
    path = folder / f'resume_{stamp["slot"]}.pt'
    check(sha(path) == stamp["sha256"], "checkpoint checksum")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    step = data["step"]
    check(data["identity"] == identity and 1 <= step == stamp["step"] <= STEPS
          and data["sampler"]["cursor"] == len(data["losses"]) == step
          and torch.equal(data["sampler"]["after_order"], generator.get_state()), "sampler or update mismatch")
    net.load_state_dict(data["model"], strict=True)
    ema.load_state_dict(data["ema"], strict=True)
    opt.load_state_dict(data["optimizer"])
    sched.load_state_dict(data["scheduler"])
    generator.set_state(data["sampler"]["after_order"])
    losses[:step].copy_(data["losses"])
    check_steps(step, opt, sched)
    restore_rng(data["rng"], losses.device)
    print("RESTORED", step, flush=True)
    return step, data["log"]
