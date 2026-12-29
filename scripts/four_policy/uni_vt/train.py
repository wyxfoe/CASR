"""One controller-owned clean51 VT job. No dispatch or device selection by host."""
from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time

import numpy as np
import torch

from train_univtac_vt import batch, check_adapter, load_bank, validate
from univtac_vt_data import NTRAIN, NVAL, ORDER, SPLIT
from vt_baselines import training as native
from vt_baselines.common import ARMS, BATCH, KEYS, STEPS, UNI, check, digest, read, sha, write
from vt_baselines.models import build

# Frozen identities of the audited four-image cache and seed-zero recipes.
DATA = "f9326c25768c54e65face309517adcc464cc2834caa4c1f69a829c4bb53debd4"
RECIPES = {
    "act": "e7ba8be6b9dda5d2a485060938f110fbf790cf9efa5d7553b138187bd95acb03",
    "diffusion": "310f5c34742ba76da71474fab7e0c0111403af7796152408675ba0b2fb81f89b",
}
PARAMS = {"act": 73892176, "diffusion": 274084720}
INTERVAL = 2000
SEALED = ("config.json", "manifest.json", "order.npy", "preflight.json",
          "losses.npy", "progress.jsonl", "model.safetensors")


def key(method, seed):
    check(method in ARMS and type(seed) is int and seed in (1, 2), "outside clean51 VT training whitelist")
    return f"{method}_s{seed}"


def order_sha(order):
    return hashlib.sha256(order.detach().cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)  # CPU and CUDA
    np.random.seed(seed)


def fresh(bank, method, seed, dev):
    key(method, seed)
    seed_all(seed)
    net = build(method, bank["stats"], training=True, device=dev)
    meta = native._manifest(net, bank, batch, validate, method, UNI, seed)
    check(meta["params"] == PARAMS[method] and digest(dict(meta["config"], seed=0)) == RECIPES[method],
          "seed-independent native recipe/statistics drift")
    sampler = torch.Generator(device=dev).manual_seed(1000 + seed)
    order = native._order(sampler, NTRAIN)
    check(order.shape == (STEPS, BATCH) and order_sha(order) != ORDER, "seed-zero order reused")
    meta.update(initialization_sha256=native._init_sha(net), order_sha256=order_sha(order),
                sampler_seed=1000 + seed, split_sha256=SPLIT, stats_sha256=digest(meta["config"]["stats"]),
                entry_sha256=sha(__file__), checkpoint_interval=INTERVAL,
                final_weights="ema" if method == "diffusion" else "model")
    # data.order_sha256 is the historical cache reference only. The actual order
    # is the independent per-seed CUDA draw recorded in the top-level fields.
    return net, order, sampler, meta


def same_job(a, b):
    # Moving an interrupted job to another H200 on this host is allowed.
    return {k: v for k, v in a.items() if k != "uuid"} == {k: v for k, v in b.items() if k != "uuid"}


def preflight(path, bank, method, seed, dev):
    net, order, _, meta = fresh(bank, method, seed, dev)
    data = batch(bank, method, order[0])
    state = data["observation.state"]
    moments = bank["stats"]["observation.state"]
    mean, std = [torch.as_tensor(moments[k], device=dev) for k in ("mean", "std")]
    restored = net.normalize_inputs({"observation.state": state})["observation.state"] * std + mean
    torch.testing.assert_close(restored, state, rtol=2e-6, atol=2e-6)
    evidence = native._preflight(net, data, method, meta, path.parent)
    evidence.update(state_inverse_max_error=(restored-state).abs().max().item(),
                    first_batch_sha256=order_sha(order[0]))
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        report = Path(tmp) / "proof.json"
        write(report, dict(manifest=meta, evidence=evidence))
        os.link(report, path)
    print("PREFLIGHT", method, seed, evidence, flush=True)


def check_proof(proof, meta, order):
    ev = proof["evidence"]
    check(same_job(proof["manifest"], meta) and ev["updates"] == 0 and ev["batch"] == BATCH and
          ev["first_batch_sha256"] == order_sha(order[0]), "preflight/rebuild mismatch")
    for name in KEYS:
        check(all(np.isfinite(ev["streams"][name][field]) and ev["streams"][name][field] > 0
                  for field in ("input_var", "feature_var", "feature_grad_l2", "param_grad_l2")),
              f"missing native gradient or signal for {name}")


def rng_state(sampler):
    # Use plain lists for NumPy so checkpoints only need the weights-only unpickler.
    typ, keys, pos, has, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(typ, keys.tolist(), pos, has, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(sampler.device),
                sampler=sampler.get_state())


def restore_rng(state, sampler):
    typ, keys, pos, has, cached = state["numpy"]
    np.random.set_state((typ, np.asarray(keys, dtype=np.uint32), pos, has, cached))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], sampler.device)
    sampler.set_state(state["sampler"])


def save_checkpoint(folder, step, payload):
    """Publish a complete immutable checkpoint atomically. Ignore interrupted temp files."""
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "state.pt"
        with p.open("xb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.link(p, folder / f"step_{step:04d}_{sha(p)}.pt")
    print("CHECKPOINT", step, flush=True)


def load_checkpoint(folder, meta, sampler):
    files = sorted(folder.glob("step_*.pt"))
    check(files, "no complete checkpoint, refusing restart")
    p = files[-1]
    match = re.fullmatch(r"step_([0-9]{4})_([0-9a-f]{64})\.pt", p.name)
    check(match and sha(p) == match[2], "invalid resume digest")
    state = torch.load(p, map_location="cpu", weights_only=True)
    step = state["step"]
    check(step == int(match[1]) and 0 < step <= STEPS and step % INTERVAL == 0 and
          state["manifest"] == digest(meta) and state["cursor"] == step and
          state["losses"].shape == (step,) and torch.isfinite(state["losses"]).all() and
          torch.equal(sampler.get_state(), state["rng"]["sampler"]), "invalid sampler or state")
    dp = meta["policy"] == "diffusion"
    check((state["ema"] is not None) == dp and (state["scheduler"] is not None) == dp and
          (not dp or state["scheduler"]["last_epoch"] == step), "scheduler or EMA mismatch")
    return state


def publish(src, dst):
    if dst.exists():
        check(sha(dst) == sha(src), f"conflicting sealed file {dst.name}")
    else:
        os.link(src, dst)


def initialize(folder, net, order, meta, proof):
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "new"
        staging.mkdir()
        write(staging / "manifest.json", meta)
        write(staging / "preflight.json", proof)
        net.config.save_pretrained(staging)
        np.save(staging / "order.npy", order.cpu().numpy().astype("<i8"), allow_pickle=False)
        (staging / "resume").mkdir()
        staging.rename(folder)


def verify_steps(opt, step):
    check({int(s["step"]) for s in opt.state.values()} == {step}, "actual AdamW step mismatch")


def train(folder, bank, net, order, sampler, meta, resume):
    from diffusers.optimization import get_cosine_schedule_with_warmup
    from safetensors.torch import save_model

    method = meta["policy"]
    dp = method == "diffusion"
    opt = native._optimizer(net, dp)
    scheduler = ema = None
    if dp:
        scheduler = get_cosine_schedule_with_warmup(opt, num_warmup_steps=500, num_training_steps=STEPS)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
    net.train()
    losses = torch.empty(STEPS, device=order.device)
    rows, cursor, seconds = [], 0, 0.
    states = folder / "resume"
    if resume:
        state = load_checkpoint(states, meta, sampler)
        cursor, seconds, rows = state["step"], state["seconds"], state["rows"]
        net.load_state_dict(state["net"], strict=True)
        opt.load_state_dict(state["opt"])
        verify_steps(opt, cursor)
        if dp:
            scheduler.load_state_dict(state["scheduler"])
            ema.load_state_dict(state["ema"], strict=True)
        losses[:cursor].copy_(state["losses"])
        restore_rng(state["rng"], sampler)
        del state
        print("RESUMED", cursor, flush=True)

    start = time.monotonic()
    # Keep interrupted attempts separate. Only the committed prefix enters progress.jsonl.
    with (states / f"attempt_{time.time_ns()}.jsonl").open("x") as log:
        for step, idx in enumerate(order[cursor:].unbind(), cursor + 1):
            data = batch(bank, method, idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = net(data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
            opt.step()
            if dp:
                scheduler.step()
                with torch.no_grad():
                    decay = min(.9999, 1-step**(-.75))
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1-decay)
            losses[step-1] = loss.detach()
            if step in (1, 10, 50) or step % 250 == 0:
                row = dict(step=step, loss=float(loss.detach()), lr=opt.param_groups[0]["lr"],
                           seconds=round(seconds+time.monotonic()-start, 3),
                           peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(row, flush=True)
            if step % INTERVAL == 0:
                verify_steps(opt, step)
                check(torch.isfinite(losses[:step]).all(), "non-finite loss")
                save_checkpoint(states, step, dict(
                    manifest=digest(meta), step=step, cursor=step, rng=rng_state(sampler),
                    net=net.state_dict(), opt=opt.state_dict(), rows=rows,
                    seconds=seconds+time.monotonic()-start, losses=losses[:step].cpu(),
                    scheduler=scheduler.state_dict() if dp else None,
                    ema=ema.state_dict() if dp else None))
    verify_steps(opt, STEPS)
    with tempfile.TemporaryDirectory(dir=states) as tmp:
        tmp = Path(tmp)
        np.save(tmp / "losses.npy", losses.cpu().numpy(), allow_pickle=False)
        (tmp / "progress.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows))
        save_model(ema if dp else net, str(tmp / "model.safetensors"))
        for name in ("losses.npy", "progress.jsonl", "model.safetensors"):
            publish(tmp / name, folder / name)
        write(tmp / "trained.json", dict(steps=STEPS, seconds=seconds+time.monotonic()-start,
              order_sha256=meta["order_sha256"], sha256={k: sha(folder / k) for k in SEALED}))
        publish(tmp / "trained.json", folder / "trained.json")


def finish(folder, bank, method, dev):
    """Run the original 65-window validation on terminal weights only."""
    stamp = read(folder / "trained.json")
    check(set(stamp["sha256"]) == set(SEALED), "invalid terminal receipt")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        tmp = Path(tmp)
        for name in (*SEALED, "trained.json"):
            os.link(folder / name, tmp / name)
        native._validate(tmp, bank, validate, method, dev)
        for name in ("val.npz", "eval_val.json", "completed.json"):
            publish(tmp / name, folder / name)
    print("COMPLETE", folder, flush=True)


def run(root, cache, method, seed, phase):
    name = key(method, seed)
    check(phase in ("check", "train", "resume", "validate"), "phase")
    for var, n in [("CASR_GIT_REVISION", 40), ("CASR_ARCHIVE", 64)]:
        check(re.fullmatch(f"[0-9a-f]{{{n}}}", os.environ.get(var, "")), f"missing/invalid {var}")
    check(torch.cuda.device_count() == 1, "controller must expose one leased device")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    folder = root / "train" / UNI / name
    folder.parent.mkdir(parents=True, exist_ok=True)
    proof_path = folder.parent / f".{name}.preflight.json"
    with (folder.parent / f".{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recovery = phase in ("resume", "validate")
        check(folder.exists() == recovery and not (folder / "completed.json").exists(),
              "refusing duplicate/missing/complete training key")
        bank = load_bank(cache, dev)
        check((bank["nt"], bank["n"]) == (NTRAIN, NTRAIN+NVAL) and digest(bank["meta"]) == DATA,
              "wrong VT reference cache")
        check_adapter(bank, method, dev)
        if not recovery and not proof_path.exists():
            preflight(proof_path, bank, method, seed, dev)
            gc.collect()
            torch.cuda.empty_cache()
        proof = read(folder / "preflight.json" if recovery else proof_path)
        net, order, sampler, meta = fresh(bank, method, seed, dev)
        check_proof(proof, meta, order)
        if phase == "check":
            print("ZERO UPDATES", name, proof_path, flush=True)
            return
        if recovery:
            previous = read(folder / "manifest.json")
            check(same_job(previous, meta), "resume job identity mismatch")
            meta = previous
            np.testing.assert_array_equal(np.load(folder / "order.npy", allow_pickle=False), order.cpu().numpy())
        else:
            initialize(folder, net, order, meta, proof)
        if not (folder / "trained.json").exists():
            check(phase != "validate", "validation requires terminal weights")
            train(folder, bank, net, order, sampler, meta, recovery)
        del net, order
        gc.collect()
        torch.cuda.empty_cache()
        finish(folder, bank, method, dev)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="controller run root containing train/")
    parser.add_argument("--cache", required=True, type=Path, help="archived UniVTAC VT cache")
    parser.add_argument("--method", "--policy", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int, choices=(1, 2))
    parser.add_argument("--phase", required=True, choices=("check", "train", "resume", "validate"))
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
