"""Stateless, full-block Recog 07 DP-VT worker for the official development bridge."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vt_baselines.common import digest, read, sha
from vt_baselines.models import IMPLEMENTATION

from .model import CONFIG, build, check_stats, observation, runtime_sources, sample
from .protocol import (METHOD, NTRAIN, NVAL, ORDERS, STEPS, TASK, check, pixels,
                       sample_seed)

__all__ = ["load_model", "predict", "sample_seed"]


def online(state, images, device):
    check(state.dtype == np.float32 and state.shape == (2, 9) and np.isfinite(state).all(),
          "expected two finite raw joint_pos rows")
    return observation(torch.as_tensor(state[None].copy(), device=device),
                       torch.as_tensor(pixels(images)[None], device=device))


@torch.inference_mode()
def predict(model, state, images, noise_seed, *, evidence=None):
    """One native DDIM draw, no truncation, no action clipping, no stored episode context."""
    data = online(state, images, next(model.parameters()).device)
    return sample(model, data, noise_seed, evidence)[0].cpu().numpy()


def check_manifest(meta, seed):
    check(type(seed) is int and seed in range(3)
          and meta["task"] == TASK and meta["policy"] == METHOD and meta["seed"] == seed
          and meta["train"] == NTRAIN and meta["val"] == NVAL and meta["weights"] == "final_ema"
          and meta["config"] == CONFIG and meta["config_sha256"] == digest(CONFIG)
          and meta["lerobot"] == IMPLEMENTATION[METHOD] and meta["runtime_sources"] == runtime_sources()
          and meta["order_sha256"] == ORDERS[seed] and meta["stats_sha256"] == digest(meta["stats"]),
          "checkpoint identity, runtime or protocol mismatch")


def restore(path, meta, device):
    from safetensors.torch import load_model as load_weights
    check_manifest(meta, meta["seed"])
    model = build(meta["stats"], device)
    load_weights(model, str(path), strict=True)
    check(sum(p.numel() for p in model.parameters()) == meta["params"], "parameter count")
    check_stats(model, meta["stats"])
    return model.eval()


def load_model(folder, device, *, expected_sha256=None, seed=None):
    """Verify a completed final EMA export without needing the optimizer or training cache."""
    folder = Path(folder)
    stamp = read(folder / "completed.json")
    files = stamp["sha256"]
    check({"manifest.json", "config.json", "model.safetensors", "preflight.json",
           "probe.npz", "eval_val.json", "val.npz", "order.npy", "progress.jsonl"} <= files.keys(),
          "incomplete training receipt")
    for name, value in files.items():
        check(Path(name).name == name and not (folder / name).is_symlink()
              and sha(folder / name) == value, f"corrupt artifact {name}")
    meta = read(folder / "manifest.json")
    seed = meta["seed"] if seed is None else seed
    check_manifest(meta, seed)
    check(folder.name == f"diffusion_s{seed}" and stamp["steps"] == STEPS and stamp["seed"] == seed
          and stamp["order_sha256"] == ORDERS[seed] and stamp["weights"] == "final_ema"
          and expected_sha256 in (None, files["model.safetensors"]), "wrong final checkpoint")
    torch.set_float32_matmul_precision("high")
    return restore(folder / "model.safetensors", meta, device)
