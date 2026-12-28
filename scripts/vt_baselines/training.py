"""Fixed-budget VT fits. Preflight is an independent zero-update process.

Only the final model is eligible for validation. A failed validation can
resume from the sealed final weights without optimizing a second time.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import time

import numpy as np
import torch

from .common import ARMS, BATCH, FR3, H, KEYS, STEPS, UNI, check, digest, read, sha, write
from .models import IMPLEMENTATION, RESNET, block, build, load_weights, source_hashes


def _manifest(net, bank, batch, validate, arm, task, seed):
    import diffusers
    cfg = net.config
    dp = arm == "diffusion"
    spec = dict(task=task, arm=arm, seed=seed, batch=BATCH, steps=STEPS, horizon=H,
                keys=list(KEYS), image_shape=[3, 256, 256], state_dim=8, n_obs_steps=cfg.n_obs_steps,
                action_offset=1, prefix=8 if task == UNI else None,
                prefix_start=int(dp and task == UNI), validation_count=8 if task == UNI else H,
                label_offsets=list(range(H)) if dp and task == UNI else list(range(1, H+1)),
                units="7 rad, first finger m / 0.04" if task == UNI else "dit02 absolute action",
                initialization="random" if dp else "ImageNet1K_V1",
                vision="shared ResNet18, ordered per-camera features" if dp else
                       "shared RGB ResNet18, separate stock ResNet18 copies per finger",
                criterion="epsilon MSE" if dp else f"L1 + {cfg.kl_weight} KL",
                optimizer="AdamW", lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay,
                backbone_lr=None if dp else cfg.optimizer_lr_backbone, grad_clip=10,
                betas=list(cfg.optimizer_betas if dp else (.9, .999)), precision="bf16 autocast",
                schedule="cosine after 500 warmup" if dp else "constant",
                ema="min(.9999,1-step**(-.75))" if dp else None,
                sampling="DDIM 20, train T=100, clip_sample=False" if dp else "zero latent",
                draw_count=4 if dp and task != UNI else 1,
                train_sampler="torch.randint with replacement, CUDA generator 1000+seed",
                stats={k: {p: np.asarray(a).tolist() for p, a in v.items()} for k, v in bank["stats"].items()})
    check(sha(inspect.getfile(type(net))) == IMPLEMENTATION[arm], "policy source")
    return dict(task=task, policy=arm, seed=seed, git=os.environ["CASR_GIT_REVISION"],
                archive=os.environ["CASR_ARCHIVE"], shared=source_hashes(), lerobot=IMPLEMENTATION[arm],
                source={Path(p).name: sha(p) for p in map(inspect.getfile, map(inspect.unwrap, (batch, validate)))},
                device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                host=platform.node(), torch=str(torch.__version__), cuda=torch.version.cuda,
                diffusers=diffusers.__version__, pretrained=None if dp else RESNET,
                params=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                train=int(bank["nt"]), val=int(bank["n"]-bank["nt"]), data=bank["meta"],
                data_sha256=digest(bank["meta"]), config=spec, config_sha256=digest(spec))


def _init_sha(net):
    h = hashlib.sha256()
    for key, value in net.state_dict().items():
        h.update(key.encode() + b"\0")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _check_grad(net, data, arm):
    """Observe the native loss graph. No modified images, optimizer, or steps."""
    features = []

    def observe(module, inputs, out):
        f = out["feature_map"] if arm == "act" else out
        f.retain_grad()
        features.append(f)

    enc = net.model.backbone if arm == "act" else net.diffusion.rgb_encoder
    hook = enc.register_forward_hook(observe)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, components = net(data)
        loss.backward()
    finally:
        hook.remove()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
    check(torch.isfinite(loss) and norm > 0, "loss/backprop")
    if arm == "act":
        check(len(features) == 4, "missing ACT images")
        pairs = [(f.detach(), f.grad) for f in features]
        trunks = (enc.rgb, enc.rgb, enc.left, enc.right)
    else:
        # Native rearrange(b s n ... -> (b s n) ...) in _prepare_global_conditioning.
        check(len(features) == 1, "unexpected DP encoder")
        f, = features
        pairs = [(f.detach().reshape(-1, 4, f.shape[-1])[:, i],
                  f.grad.reshape(-1, 4, f.shape[-1])[:, i]) for i in range(4)]
        trunks = (enc,)*4
    evidence = {}
    for key, (value, grad), trunk in zip(KEYS, pairs, trunks, strict=True):
        image = data[key]
        pgrad = torch.stack([p.grad.float().norm() for p in trunk.parameters() if p.grad is not None]).norm()
        record = dict(input_min=image.min().item(), input_max=image.max().item(),
                      input_var=image.var().item(), feature_var=value.float().var().item(),
                      feature_grad_l2=grad.float().norm().item(), param_grad_l2=pgrad.item())
        check(0 <= record["input_min"] < record["input_max"] <= 1 and
              all(np.isfinite(v) and v > 0 for k, v in record.items() if k != "input_min"), key)
        evidence[key] = record
    net.zero_grad(set_to_none=True)
    return dict(loss=loss.item(), components=components, total_grad_l2=float(norm), streams=evidence)


def _preflight(net, data, arm, meta, directory):
    from safetensors.torch import save_model, load_model
    check(set(data) == set(KEYS) | {"observation.state", "action", "action_is_pad"}, "input keys")
    act = data["action"]
    check(act.shape == (BATCH, H, 8) and torch.isfinite(act).all() and
          data["action_is_pad"].dtype == torch.bool and data["action_is_pad"].shape == (BATCH, H),
          "action and padding")
    check(not data["action_is_pad"][:, meta["config"]["prefix_start"]:].any(), "unexpected padding")
    inverse = net.unnormalize_outputs(net.normalize_targets({"action": act}))["action"]
    torch.testing.assert_close(inverse, act, atol=2e-6, rtol=2e-6)
    start = time.monotonic()
    # Diffusers 0.33 add_noise moves a non-state_dict tensor to CUDA.
    # As in the native RGB fit, the deployment EMA has its own scheduler
    # created *before* training. Exercise exactly this path for reload.
    if arm == "diffusion":
        deployment_scheduler = copy.deepcopy(net.diffusion.noise_scheduler)
    evidence = _check_grad(net.train(), data, arm)
    sample = {k: v[:3] for k, v in data.items()}
    torch.manual_seed(1731)
    if arm == "diffusion":
        transient = block(net, arm, sample)
        old = net.diffusion.noise_scheduler
        torch.testing.assert_close(old.alphas_cumprod.cpu(), deployment_scheduler.alphas_cumprod, rtol=0, atol=0)
        evidence["scheduler_device_after_loss"] = str(old.alphas_cumprod.device)
        evidence["scheduler_device_ema"] = str(deployment_scheduler.alphas_cumprod.device)
        net.diffusion.noise_scheduler = deployment_scheduler
        torch.manual_seed(1731)
    reference = block(net, arm, sample)
    if arm == "diffusion":
        evidence["loss_vs_deployment_scheduler_max"] = float((reference-transient).abs().max())
    check(torch.isfinite(reference).all(), "prediction")
    if arm == "diffusion":
        torch.manual_seed(1731)
        prior = torch.randn(3, H, 8, device=act.device)
        explicit = block(net, arm, sample, noise=prior)
        torch.testing.assert_close(reference, explicit, atol=1e-6, rtol=1e-6)
        evidence["fixed_draw_max_error"] = float((reference-explicit).abs().max())
    # Use the same storage and load path as the released weights.
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        file = Path(scratch) / "model.safetensors"
        save_model(net, str(file))
        other = build(arm, device=act.device)
        load_model(other, str(file), strict=True)
        torch.manual_seed(1731)
        duplicate = block(other, arm, sample)
        torch.testing.assert_close(reference, duplicate, atol=1e-6, rtol=1e-6)
    evidence.update(inverse_max_error=(inverse-act).abs().max().item(),
                    reload_max_error=(reference-duplicate).abs().max().item(),
                    batch=len(act), updates=0, seconds=time.monotonic()-start,
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    return evidence


def _optimizer(net, dp):
    cfg = net.config
    opt = torch.optim.AdamW(net.get_optim_params(), lr=cfg.optimizer_lr,
                            weight_decay=cfg.optimizer_weight_decay,
                            betas=cfg.optimizer_betas if dp else (.9, .999), fused=True)
    check({id(p) for g in opt.param_groups for p in g["params"] if p.requires_grad} ==
          {id(p) for p in net.parameters() if p.requires_grad}, "optimizer parameter coverage")
    return opt


def _order(generator, n):
    # Generate one call per step, matching dit02 / rgbnative01 even for a non-power-of-two n.
    return torch.stack([torch.randint(n, (BATCH,), generator=generator, device=generator.device)
                        for _ in range(STEPS)])


def _train(folder, net, bank, batch, order, meta, report):
    from safetensors.torch import save_model
    from diffusers.optimization import get_cosine_schedule_with_warmup
    arm = meta["policy"]
    dp = arm == "diffusion"
    opt = _optimizer(net, dp)
    if dp:
        scheduler = get_cosine_schedule_with_warmup(opt, num_warmup_steps=500, num_training_steps=STEPS)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "manifest.json", meta)
    write(folder / "preflight.json", report)
    net.config.save_pretrained(folder)
    np.save(folder / "order.npy", order.cpu().numpy().astype("<i8"), allow_pickle=False)
    net.train()
    losses = torch.empty(STEPS, device=order.device)
    start = time.monotonic()
    with (folder / "progress.jsonl").open("x") as fp:
        for step, idx in enumerate(order.unbind(), 1):
            data = batch(bank, arm, idx)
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
                           seconds=round(time.monotonic()-start, 3),
                           peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                print(json.dumps(row, allow_nan=False), file=fp, flush=True)
                print(row, flush=True)
    steps = {int(state["step"]) for state in opt.state.values()}
    check(steps == {STEPS} and torch.isfinite(losses).all(), "actual optimizer steps")
    np.save(folder / "losses.npy", losses.cpu().numpy(), allow_pickle=False)
    save_model(ema if dp else net, str(folder / "model.safetensors"))
    write(folder / "trained.json", dict(steps=STEPS, seconds=time.monotonic()-start,
          order_sha256=meta["order_sha256"], sha256={p.name: sha(p) for p in sorted(folder.iterdir())}))


def _validate(folder, bank, validate, arm, dev):
    trained = read(folder / "trained.json")
    check(trained["steps"] == STEPS, "unfinished optimization")
    for name, checksum in trained["sha256"].items():
        check(sha(folder / name) == checksum, name)
    model = load_weights(folder, dev)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        validate(model, bank, arm, Path(scratch), dev)
        for p in Path(scratch).iterdir():
            check(not (folder / p.name).exists() and p.is_file(), f"existing/invalid evaluation {p.name}")
            p.rename(folder / p.name)
    check(all((folder / f).is_file() for f in ("eval_val.json", "val.npz")), "validation incomplete")
    write(folder / "completed.json", dict(steps=STEPS, order_sha256=trained["order_sha256"],
          train_seconds=trained["seconds"], validation_seconds=time.monotonic()-start,
          sha256={p.name: sha(p) for p in sorted(folder.iterdir())}))
    print("COMPLETE", folder, flush=True)


def run(bank, batch, validate, out, task, arm, seed, phase):
    check((task == UNI and seed == 0 or task in FR3 and seed in range(3)) and arm in ARMS,
          "outside fixed training matrix")
    check(phase in ("check", "train", "validate"), "phase")
    check(0 < bank["nt"] < bank["n"] and (task != UNI or (bank["nt"], bank["n"]) == (515, 580)),
          "window counts")
    folder = out / task / f"{arm}_s{seed}"
    report = out.parent / "preflight" / task / os.environ["CASR_GIT_REVISION"] / f"{arm}_s{seed}.json"
    dev = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    torch.cuda.set_device(dev)
    if phase == "validate":
        old = read(folder / "manifest.json")
        check(old["data_sha256"] == digest(bank["meta"]) and old["seed"] == seed
              and old["policy"] == arm and old["task"] == task and not (folder/"completed.json").exists(),
              "invalid validation recovery")
        return _validate(folder, bank, validate, arm, dev)
    check(not folder.exists(), f"refusing duplicate model {folder}")
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(arm, bank["stats"], training=True, device=dev)
    meta = _manifest(net, bank, batch, validate, arm, task, seed)
    order = _order(torch.Generator(device=dev).manual_seed(seed+1000), bank["nt"])
    order_sha = hashlib.sha256(order.cpu().numpy().astype("<i8").tobytes()).hexdigest()
    if bank.get("reference") is not None:
        check(order_sha == bank["reference"], "different training windows")
    meta.update(initialization_sha256=_init_sha(net), order_sha256=order_sha)
    if phase == "check":
        check(not report.exists(), "preflight already recorded")
        report.parent.mkdir(parents=True, exist_ok=True)
        evidence = _preflight(net, batch(bank, arm, order[0]), arm, meta, report.parent)
        write(report, dict(manifest=meta, evidence=evidence))
        print("PREFLIGHT", task, arm, seed, evidence, flush=True)
        return
    proof = read(report)
    check(digest({k: v for k, v in proof["manifest"].items() if k != "uuid"}) ==
          digest({k: v for k, v in meta.items() if k != "uuid"}) and proof["evidence"]["updates"] == 0,
          "preflight identity mismatch")
    _train(folder, net, bank, batch, order, meta, proof)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    _validate(folder, bank, validate, arm, dev)
