"""Evaluate the same raw-action windows under multiple Gaussian starts.

Only the sampling start varies between action draws. Use the existing evaluation
function and its singleton kernels, cache observations once per checkpoint, and
verify draw zero against the original validation report when supplied.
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
from torch.utils.data import default_collate

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import save_arrays, save_json, window_metadata
from scripts.eval_policy import evaluate_windows, held_out_windows, prediction_hash, summarize
from scripts.train_policy import (DIM, RAW_DIM, FrozenTactileTokenizer, encode_conditioning,
                                  json_hash, load_policy, load_video_head)
from tacloop.data import DEFAULT_CACHE, EpisodeDataset
from tacloop.splits import split_names
from tacloop.video_memory import VideoMemory


class ConditionedWindows:
    """Cache the unmodified evaluation inputs on CPU without retaining images."""

    @torch.inference_mode()
    def __init__(self, dataset, groups, conditioning):
        self.rows = {}
        for indices in groups.values():
            for i in indices:
                sample = dataset.sample(i, load_cams=False)
                z, mem = conditioning(default_collate([sample]))
                row = {key: sample[key] for key in ("episode", "t", "proprio", "action", "action_now")}
                row.update(tokens=z[0].cpu(), memory=mem[0].cpu())
                self.rows[i] = row
                if len(self.rows) % 16 == 0:
                    print(f"Conditioned {len(self.rows)} windows", flush=True)

    def sample(self, index, *, load_cams=False):
        return self.rows[index]


def sample_draws(policy, cached, groups, seeds, device, amp_dtype):
    """The window selection stays fixed. Flow diagnostics are reported only for draw zero."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct sampler seeds")
    draws, hashes = [], []
    for i, seed in enumerate(seeds):
        # No donors are used here. Stage one episode at a time to avoid a second
        # full copy of the observations when scoring every in-sample window.
        results = {}
        for episode, indices in groups.items():
            results.update(evaluate_windows(policy, cached, {episode: indices}, 1, device, amp_dtype, seed,
                                            lambda batch: (batch["tokens"], batch["memory"]), intervene=False))
        if not i:
            keys = sorted(results)
            target = np.stack([results[k]["target"].numpy() for k in keys])
            anchor = np.stack([results[k]["anchor"].numpy() for k in keys])
            flow_mse, scores = summarize(results)
        elif sorted(results) != keys:
            raise ValueError("Window identity changed between draws")
        draws.append(np.stack([results[k]["prediction"].numpy() for k in keys]))
        hashes.append(prediction_hash(results))
        print(f"{policy.model.read_mode} sample seed={seed} sha256={hashes[-1]}", flush=True)
    samples = np.stack(draws)
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite predictions")
    episodes, times = zip(*keys)
    meta = {**window_metadata(keys, target, anchor), "sampler_seeds": list(seeds),
            "prediction_sha256": hashes, "first_flow_mse": flow_mse, "first_horizons": scores}
    arrays = dict(pred=samples, true=target, anchor=anchor, episode=np.array(episodes), t=np.array(times),
                  sampler_seeds=np.array(seeds, dtype=np.uint64))
    return meta, arrays


def check_reference(meta, reference):
    for key in ("config_hash", "split", "windows", "seed", "episode_window_counts", "fusion", "read_mode"):
        if reference[key] != meta[key]:
            raise ValueError(f"Original evaluation differs in {key}")
    if (reference["seed"] != meta["sampler_seeds"][0]
            or reference["prediction_sha256"] != meta["prediction_sha256"][0]):
        raise ValueError("First draw does not reproduce the original predictions")
    np.testing.assert_allclose(reference["flow_mse"], meta["first_flow_mse"], rtol=1e-7, atol=1e-10)


def evaluation_names(ckpt, dataset, split, manifest):
    if sorted(dataset.files) != sorted(ckpt["episodes"]):
        raise ValueError("Cache episodes differ from checkpoint")
    train, val, _ = split_names(ckpt["episodes"])
    if split == "val":
        return val
    if not manifest or manifest["config_hash"] != ckpt["config_hash"]:
        raise ValueError("In-sample diagnostics require the matching training manifest")
    names = manifest["used_episodes"]["train"]
    if not names or not set(names) <= set(train):
        raise ValueError("Invalid training subset in manifest")
    return names


def evaluate(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = ((torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
           if device.type == "cuda" else None)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    policy = load_policy(ckpt).eval().to(device)
    native = policy.model.read_mode
    modes = [native]
    if args.both_modes:
        modes.append({"fixed": "refresh", "refresh": "fixed"}[native])
    manifest_file = args.ckpt.with_name("manifest.json")
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else None
    tokenizer = FrozenTactileTokenizer(ckpt["tokenizer"]).to(device)
    if not tokenizer.no_vq:
        raise ValueError("This experiment requires the continuous tokenizer")
    with closing(EpisodeDataset(args.cache)) as dataset:
        names = evaluation_names(ckpt, dataset, args.split, manifest)
        groups = held_out_windows(dataset, names, args.windows, np.random.default_rng(args.seed), False)
        video = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
        load_video_head(video, ckpt)
        video.to(device)
        cached = ConditionedWindows(dataset, groups,
                                    lambda batch: encode_conditioning(tokenizer, video, dataset, batch, device))
    del video, tokenizer
    with args.ckpt.open("rb") as f:
        sha = hashlib.sha256()
        for part in iter(lambda: f.read(2**20), b""):
            sha.update(part)
    metadata = {"ckpt": str(args.ckpt), "checkpoint_sha256": sha.hexdigest(), "step": ckpt["step"],
                "config_hash": ckpt["config_hash"], "fusion": policy.model.casr.fusion,
                "train_read_mode": native, "n_loops": policy.model.n_loops, "nfe": policy.nfe,
                "train_seed": ckpt["args"]["seed"], "seed": args.seed, "split": args.split,
                "split_sha256": json_hash(sorted(names)), "amp": str(amp), "torch": str(torch.__version__)}
    for mode in modes:
        policy.model.read_mode = mode
        summary, arrays = sample_draws(policy, cached, groups, args.sample_seeds, device, amp)
        meta = {**metadata, "read_mode": mode, **summary}
        if args.reference and mode == native:
            check_reference(meta, json.loads(args.reference.read_text()))
            meta["reference_matched"] = True
        save_arrays(args.out / (mode + ".npz"), **arrays)
        save_json(args.out / (mode + ".json"), meta)
        print(f"Saved {mode} to {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--windows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0, help="window selection only")
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--split", choices=("val", "train-subset"), default="val")
    parser.add_argument("--both-modes", action="store_true")
    parser.add_argument("--reference", type=Path, help="original eval_val.json for bitwise verification")
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    args = parser.parse_args()
    if len(set(args.sample_seeds)) != len(args.sample_seeds) or any(
            s < 0 or s >= 2**64 for s in [args.seed, *args.sample_seeds]):
        parser.error("Use distinct nonnegative 64-bit sample seeds and a nonnegative window seed")
    if args.out.exists():
        parser.error("Output exists, choose a new directory")
    args.out.mkdir(parents=True, exist_ok=False)
    evaluate(args)


if __name__ == "__main__":
    main()
