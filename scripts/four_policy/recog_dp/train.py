"""One master-authorized Recog 07 DP-VT fit. Never launches another process."""
from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import json
import os
from pathlib import Path
import re
import signal
import tempfile
import time

import numpy as np
import torch

from recog07_freeze_train_data import SPLIT, publish
from vt_baselines.common import digest, read, sha, write
from vt_baselines.models import IMPLEMENTATION, source_hashes
from vt_baselines.training import _init_sha, _optimizer, _order

from .bank import batch, load_bank
from .checks import preflight, validate
from .model import CONFIG, array_sha, build, runtime_sources
from .protocol import METHOD, NTRAIN, NVAL, ORDERS, STEPS, TASK, check
from .recovery import check_steps, restore_rng, resume_boundary, rng_state, save_boundary, seed_all
from .worker import check_manifest, restore

TRAIN_STATS = "330e21094c535b1497e1c1ee4eefc269dbf0a1ee59af081341c167eac1064e8d"
INITIAL_FILES = ("manifest.json", "config.json", "order.npy", "preflight.json")
FINAL_FILES = ("model.safetensors", "losses.npy", "progress.jsonl")
VALIDATION_FILES = ("eval_val.json", "metrics_dim.json", "val.npz", "worker_check.json", "probe.npz")


def sources():
    return {**runtime_sources(), **{f: sha(Path(__file__).with_name(f)) for f in
            ("bank.py", "prepare.py", "checks.py", "train.py", "recovery.py")}}


def manifest(net, bank, seed, revision, device):
    import diffusers
    return dict(task=TASK, seed=seed, policy=METHOD, weights="final_ema", git=revision,
                archive=os.environ.get("CASR_ARCHIVE"), lerobot=IMPLEMENTATION[METHOD],
                source=sources(), shared=source_hashes(), runtime_sources=runtime_sources(),
                device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                cuda=torch.version.cuda, diffusers=diffusers.__version__, pretrained=None,
                params=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                initialization_sha256=_init_sha(net), order_sha256=ORDERS[seed],
                sampler_seed=1000+seed, split_sha256=SPLIT, train=NTRAIN, val=NVAL,
                cache_sha256=bank["cache_sha256"], plan_sha256=bank["plan_sha256"],
                stats=bank["stats"], stats_sha256=digest(bank["stats"]),
                config=CONFIG, config_sha256=digest(CONFIG))


def checksums(folder, names):
    return {f: sha(folder / f) for f in names}


def initialize(folder, bank, seed, revision, device, resume):
    seed_all(seed)
    initial = rng_state(device)
    net = build(bank["stats"], device)
    generator = torch.Generator(device=device).manual_seed(1000 + seed)
    order = _order(generator, NTRAIN)
    array = order.cpu().numpy().astype("<i8")
    check(array_sha(array) == ORDERS[seed], "sampler differs from archived CUDA exposure")
    if not resume:
        meta = manifest(net, bank, seed, revision, device)
        check_manifest(meta, seed)
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".initial-") as tmp:
            stage = Path(tmp)
            evidence = preflight(net, bank, order[0], meta, stage)
            del net
            gc.collect()
            # Rebuild from the identical CPU/CUDA/Python/NumPy state. The sampler has its own generator.
            restore_rng(initial, device)
            net = build(bank["stats"], device)
            check(meta["initialization_sha256"] == _init_sha(net), "different initialization after reset")
            write(stage / "manifest.json", meta)
            write(stage / "preflight.json", dict(manifest=meta, evidence=evidence))
            net.config.save_pretrained(stage)
            np.save(stage / "order.npy", array, allow_pickle=False)
            publish(stage / "initialized.json", dict(sha256=checksums(stage, INITIAL_FILES)))
            os.rename(stage, folder)
        print("PREFLIGHT_OK", json.dumps(evidence, allow_nan=False), flush=True)
    meta = read(folder / "manifest.json")
    check_manifest(meta, seed)
    proof = read(folder / "preflight.json")
    check(read(folder / "initialized.json")["sha256"] == checksums(folder, INITIAL_FILES)
          and np.array_equal(np.load(folder / "order.npy", allow_pickle=False), array)
          and meta["source"] == sources() and meta["shared"] == source_hashes()
          and meta["torch"] == str(torch.__version__) and meta["cache_sha256"] == bank["cache_sha256"]
          and meta["initialization_sha256"] == _init_sha(net)
          and proof["manifest"] == meta and proof["evidence"]["updates"] == 0
          and proof["evidence"]["first_indices_sha256"] == array_sha(array[0]), "different initialization or run")
    return net, generator, order, meta


def commit_files(stage, folder, names):
    """Can finish publishing after a crash. Existing bytes must match."""
    for name in names:
        src, dst = stage / name, folder / name
        if dst.exists():
            check(sha(dst) == sha(src), "refusing to replace " + name)
        else:
            with src.open("rb") as f:
                os.fsync(f.fileno())
            os.link(src, dst)


def optimize(folder, net, generator, order, meta, bank, device):
    from diffusers.optimization import get_cosine_schedule_with_warmup
    from safetensors.torch import save_model
    identity = sha(folder / "initialized.json")
    recovery = folder / "recovery"
    opt = _optimizer(net, True)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=500, num_training_steps=STEPS)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    losses = torch.empty(STEPS, device=device)
    start, log = 0, []
    if (recovery / "latest.json").exists():
        start, log = resume_boundary(recovery, identity, net, ema, opt, sched, generator, losses)
    pause = []
    def request_pause(signum, frame):
        pause.append(signum)
    old = {s: signal.signal(s, request_pause) for s in (signal.SIGTERM, signal.SIGINT)}
    t0 = time.monotonic()
    elapsed = log[-1]["seconds"] if log else 0
    net.train()
    try:
        for step in range(start+1, STEPS+1):
            data = batch(bank, order[step-1])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = net(data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
            opt.step()
            sched.step()
            with torch.no_grad():
                decay = min(.9999, 1 - step**(-.75))
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1-decay)
            losses[step-1] = loss.detach()
            if step in (1, 10, 50) or step % 250 == 0 or pause:
                row = dict(step=step, loss=loss.item(), lr=opt.param_groups[0]["lr"],
                           seconds=round(elapsed + time.monotonic()-t0, 3),
                           peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                log.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
            if step == 1:
                check_steps(step, opt, sched)
            if step % 2000 == 0 or pause:
                save_boundary(recovery, identity, step, net, ema, opt, sched, generator, losses[:step], log)
                if pause and step < STEPS:
                    print("PAUSED", step, flush=True)
                    raise SystemExit(75)
    finally:
        for signum, handler in old.items():
            signal.signal(signum, handler)
    check(torch.isfinite(losses).all() and log[-1]["step"] == STEPS, "unfinished training")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        save_model(ema, str(stage / "model.safetensors"))
        np.save(stage / "losses.npy", losses.cpu().numpy(), allow_pickle=False)
        (stage / "progress.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in log))
        commit_files(stage, folder, FINAL_FILES)
    publish(folder / "trained.json", dict(steps=STEPS, weights="final_ema", identity=identity,
            order_sha256=meta["order_sha256"], sha256=checksums(folder, FINAL_FILES)))


def finish(folder, meta, bank, device):
    trained = read(folder / "trained.json")
    check(trained["identity"] == sha(folder / "initialized.json") and trained["steps"] == STEPS
          and trained["weights"] == "final_ema" and trained["order_sha256"] == meta["order_sha256"]
          and trained["sha256"] == checksums(folder, FINAL_FILES), "invalid final training receipt")
    model = restore(folder / "model.safetensors", meta, device)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        validate(model, bank, stage)
        commit_files(stage, folder, VALIDATION_FILES)
    names = INITIAL_FILES + FINAL_FILES + VALIDATION_FILES + ("initialized.json", "trained.json")
    hashes = checksums(folder, names)
    publish(folder / "completed.json", dict(seed=meta["seed"], steps=STEPS, weights="final_ema",
            order_sha256=meta["order_sha256"], sha256=hashes))
    print("COMPLETE", TASK, METHOD, meta["seed"], hashes["model.safetensors"], flush=True)


def run(cache, out, seed, revision, resume):
    check(type(seed) is int and seed in range(3) and re.fullmatch("[0-9a-f]{40}", revision),
          "require authorized training seed and full CASR_GIT_REVISION")
    folder = out / TASK / f"diffusion_s{seed}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (folder.parent / f".{folder.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(folder.exists() == resume and not (folder / "completed.json").exists(),
              "refuse completed, duplicate or missing resume key")
        check(torch.cuda.device_count() == 1, "master must expose one exclusive CUDA device")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        bank = load_bank(cache, device)
        check(digest(bank["stats"]) == TRAIN_STATS, "non-native training normalization")
        net, generator, order, meta = initialize(folder, bank, seed, revision, device, resume)
        if not (folder / "trained.json").exists():
            optimize(folder, net, generator, order, meta, bank, device)
        del net
        gc.collect()
        torch.cuda.empty_cache()
        finish(folder, meta, bank, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="parent train/ directory")
    p.add_argument("--seed", type=int, choices=range(3), required=True)
    p.add_argument("--task", choices=[TASK], default=TASK)
    p.add_argument("--policy", choices=[METHOD], default=METHOD)
    p.add_argument("--revision", default=os.environ.get("CASR_GIT_REVISION", ""))
    p.add_argument("--resume", action="store_true", help="only for an existing, unfinished key")
    a = p.parse_args()
    run(a.cache, a.out, a.seed, a.revision, a.resume)


if __name__ == "__main__":
    main()
