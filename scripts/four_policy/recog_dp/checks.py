"""No-update checks of the real first batch, final-EMA validation and transfer packets."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_model

from vt_baselines.common import KEYS, write
from vt_baselines.training import _check_grad, _init_sha

from .bank import batch, check_adapter, packet
from .model import INPUTS, STATE, array_sha, check_stats, sample
from .protocol import BATCH, H, NTRAIN, NVAL, PREFIX, PROBE, TICKS, check, sample_seed
from .worker import predict, restore


def preflight(net, bank, idx, meta, directory):
    device = idx.device
    check_adapter(bank, device)
    check_stats(net, bank["stats"])
    data = batch(bank, idx)
    check(len(idx) == BATCH and set(data) == set(INPUTS) | {"action", "action_is_pad"}, "first batch")
    a = data["action"]
    recovered = net.unnormalize_outputs(net.normalize_targets({"action": a}))["action"]
    torch.testing.assert_close(a, recovered, atol=2e-6, rtol=2e-6)
    state = data[STATE]
    z = net.normalize_inputs({STATE: state})[STATE]
    b = net.normalize_inputs.buffer_observation_state
    x = z * (b["std"] + 1e-8) + b["mean"]
    torch.testing.assert_close(x, state, atol=2e-6, rtol=2e-6)
    # add_noise moves the training scheduler's alphas_cumprod. EMA and reload use a pristine scheduler.
    scheduler = copy.deepcopy(net.diffusion.noise_scheduler)
    changes = {}

    def observe(_, inputs, out):
        features = out.detach().reshape(BATCH, 2, 4, -1).float()
        for i, key in enumerate(KEYS):
            v = features[:, :, i]
            changes[key] = dict(batch_var=v.var(dim=0).mean().item(),
                                temporal_max=(v[:, 1]-v[:, 0]).abs().max().item())
            check(changes[key]["batch_var"] > 0, f"constant features across real windows: {key}")

    hook = net.diffusion.rgb_encoder.register_forward_hook(observe)
    try:
        evidence = _check_grad(net.train(), data, "diffusion")
    finally:
        hook.remove()
    check(len(changes) == 4 and _init_sha(net) == meta["initialization_sha256"], "preflight changed weights")
    net.diffusion.noise_scheduler = scheduler
    net.eval()
    short = {k: data[k][:3] for k in INPUTS}
    noise = sample_seed(PROBE, 0)
    ref = sample(net, short, noise)
    # The legacy generate_actions API trims internally. Compare its prefix with the full native block.
    with torch.inference_mode():
        obs = net.normalize_inputs(short)
        obs["observation.images"] = torch.stack([obs[k] for k in KEYS], dim=-4)
        torch.manual_seed(noise)
        u = net.diffusion.generate_actions(obs)
        native = net.unnormalize_outputs({"action": u})["action"]
        torch.testing.assert_close(native, ref[:, 1:1+PREFIX], atol=1e-6, rtol=1e-6)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "model.safetensors"
        save_model(net, str(path))
        reload = restore(path, meta, device)
        duplicate = sample(reload, short, noise)
    torch.testing.assert_close(ref, duplicate, atol=1e-6, rtol=1e-6)
    evidence.update(changes=changes, batch=BATCH, updates=0,
                    first_indices_sha256=array_sha(idx.cpu().numpy().astype("<i8")),
                    inverse_max_error=float((recovered-a).abs().max()),
                    state_inverse_max_error=float((x-state).abs().max()),
                    native_prefix_max_error=float((native-ref[:, 1:1+PREFIX]).abs().max()),
                    reload_max_error=float((duplicate-ref).abs().max()),
                    boundaries=90, validation_input_ticks=list(TICKS))
    return evidence


@torch.inference_mode()
def verify_probe(model, bank, directory):
    device = next(model.parameters()).device
    rows, blocks, noises = [], [], []
    for t in TICKS:
        noise = sample_seed(PROBE, t)
        data = batch(bank, torch.tensor([NTRAIN+t], device=device))
        offline = sample(model, data, noise)[0].cpu().numpy()
        evidence = {}
        online = predict(model, *packet(bank["probe"], t), noise, evidence=evidence)
        np.testing.assert_allclose(online, offline, atol=1e-6, rtol=1e-6)
        draw = torch.randn((1, H, 8), device=device, generator=torch.Generator(device=device).manual_seed(noise))
        noises.append(draw[0].cpu().numpy())
        rows.append(dict(t=t, noise_seed=noise, max_abs=float(np.max(np.abs(online-offline))),
                         worker=evidence))
        blocks.append(offline)
    np.savez_compressed(directory / "probe.npz", **bank["probe"], episode=PROBE, t=TICKS,
                        noise=np.stack(noises), expected=np.stack(blocks))
    write(directory / "worker_check.json", dict(episode=PROBE, requests=rows))
    return rows


@torch.inference_mode()
def validate(model, bank, directory):
    """Native Recog validation uses 64 contiguous windows and the first key per batch."""
    device = next(model.parameters()).device
    verify_probe(model, bank, directory)
    blocks, seeds = [], []
    for i in range(NTRAIN, NTRAIN+NVAL, 64):
        idx = torch.arange(i, min(i+64, NTRAIN+NVAL), device=device)
        rng = sample_seed(*bank["ids"][i])
        blocks.append(sample(model, batch(bank, idx), rng).cpu().numpy())
        seeds.append(rng)
    full = np.concatenate(blocks)
    native = full[:, 1:1+PREFIX]
    target = bank["target"][NTRAIN:, :PREFIX].cpu().numpy()
    check(native.shape == target.shape == (NVAL, PREFIX, 8) and np.isfinite(full).all(), "validation output")
    np.savez_compressed(directory / "val.npz", ids=bank["ids"][NTRAIN:], target=target, native=native,
                        predicted=full, batch_seeds=np.asarray(seeds, dtype=np.int64), prefix_start=1)
    d = native.astype("d") - target
    write(directory / "eval_val.json", dict(n=NVAL, prefix=PREFIX, prefix_start=1, batch=64,
          joint_mrad=float(np.sqrt(np.mean(d[..., :7]**2))*1000),
          gripper_rmse=float(np.sqrt(np.mean(d[..., 7]**2)))))
    write(directory / "metrics_dim.json", dict(n=NVAL, prefix=PREFIX,
          rmse=np.sqrt(np.mean(d*d, axis=(0, 1))).tolist()))
