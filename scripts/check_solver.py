"""Repeat a saved sampling run with one change to the number of midpoint steps.

Reproduce the original first draw bitwise before changing the integrator. Keep
the same checkpoint, read mode, loops, windows and per-window Gaussian starts.
"""

import argparse
import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import EpisodeBootstrap, save_arrays, save_json, window_errors
from scripts.eval_policy import held_out_windows
from scripts.eval_sampling import ConditionedWindows, evaluation_names, sample_draws
from scripts.summarize_sampling import check_aligned, compare, load_draws, risk_views, sampling_report
from scripts.train_policy import (DIM, RAW_DIM, FrozenTactileTokenizer, encode_conditioning,
                                  load_policy, load_video_head)
from tacloop.data import DEFAULT_CACHE, EpisodeDataset
from tacloop.video_memory import VideoMemory


def paired_comparison(original, candidate):
    """Report risk improvements separately from the size of the integration change."""
    check_aligned(original, candidate, ("episode", "t", "true", "anchor", "sampler_seeds"))
    y = original["true"]
    boot = EpisodeBootstrap(original["episode"])
    hold = window_errors(np.broadcast_to(original["anchor"][:, None], y.shape), y)
    a, b = original["pred"], candidate["pred"]
    ref, alt = risk_views(a, y), risk_views(b, y)
    shifts = window_errors(a.astype(np.float64) - b.astype(np.float64), np.zeros_like(y))
    return {"bootstrap": boot.metadata,
            "mse_gain": {view: compare(ref[view], alt[view], boot) for view in ref},
            "paired_prediction_rmse": {h: {g: float(np.sqrt(v.mean())) for g, v in groups.items()}
                                       for h, groups in shifts.items()},
            "candidate": sampling_report(b, y, boot, hold=hold)}


def repeat(ckpt_file, folder, cache, steps, mode):
    meta, original = load_draws(folder, mode)
    if steps <= 0 or steps == meta["nfe"]:
        raise ValueError("Specify a different, positive number of solver steps")
    if meta["split"] not in ("train-subset", "val"):
        raise ValueError("Only in-sample and validation diagnostics are supported")
    digest = hashlib.sha256()
    with ckpt_file.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != meta["checkpoint_sha256"]:
        raise ValueError("Reference and repeat need identical checkpoint bytes")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = ((torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
           if device.type == "cuda" else None)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    manifest = json.loads(ckpt_file.with_name("manifest.json").read_text())
    policy = load_policy(ckpt).eval().to(device)
    if (meta["config_hash"] != ckpt["config_hash"] or meta["step"] != ckpt["step"]
            or meta["n_loops"] != policy.model.n_loops or meta["nfe"] != policy.nfe
            or meta["amp"] != str(amp) or meta["torch"] != str(torch.__version__)):
        raise ValueError("Reference configuration differs")
    policy.model.read_mode = mode
    tokenizer = FrozenTactileTokenizer(ckpt["tokenizer"]).to(device)
    video = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
    load_video_head(video, ckpt)
    video.to(device)
    seeds = meta["sampler_seeds"]
    with closing(EpisodeDataset(cache)) as dataset:
        names = evaluation_names(ckpt, dataset, meta["split"], manifest)
        groups = held_out_windows(dataset, names, meta["windows"], np.random.default_rng(meta["seed"]), False)
        cached = ConditionedWindows(dataset, groups,
                                    lambda batch: encode_conditioning(tokenizer, video, dataset, batch, device))
    del video, tokenizer
    first, _ = sample_draws(policy, cached, groups, seeds[:1], device, amp)
    if first["prediction_sha256"] != meta["prediction_sha256"][:1]:
        raise ValueError("Reference prediction not reproduced")
    policy.nfe = steps
    info, candidate = sample_draws(policy, cached, groups, seeds, device, amp)
    np.testing.assert_allclose(info["first_flow_mse"], meta["first_flow_mse"], rtol=1e-12, atol=1e-14)
    paired = paired_comparison(original, candidate)
    meta.pop("reference_matched", None)
    return {**meta, **info, "nfe": steps, "original_nfe": meta["nfe"],
            "original_first_draw_reproduced": True, "original_predictions": meta["prediction_sha256"],
            "paired": paired}, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="eval_sampling output directory")
    parser.add_argument("--mode", choices=("fixed", "refresh"), default="fixed")
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--steps", type=int, required=True, help="midpoint steps, independent of K")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists, choose a new directory")
    args.out.mkdir(parents=True, exist_ok=False)
    report, candidate = repeat(args.ckpt, args.reference, args.cache, args.steps, args.mode)
    save_arrays(args.out / (args.mode + ".npz"), **candidate)
    save_json(args.out / (args.mode + ".json"), report)


if __name__ == "__main__":
    main()
