"""Evaluate a normalized policy on held-out, episode-stratified windows."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_policy import (DIM, RAW_DIM, FrozenTactileTokenizer, batches, build_policy,
                                  encode_conditioning, episode_groups, load_policy, load_video_head)
from tacloop.data import DEFAULT_CACHE, HORIZON, EpisodeDataset
from tacloop.normalization import ACTION_DIM, PROPRIO_DIM, RAW_PROPRIO_DIM
from tacloop.splits import split_names
from tacloop.video_memory import VideoMemory


def held_out_windows(dataset, names, count, rng, smoke):
    missing = set(names) - dataset.files.keys()
    if missing and not smoke:
        raise ValueError(f"Cache is missing held-out episodes from the checkpoint: {', '.join(sorted(missing))}")
    names = sorted(set(names) & dataset.files.keys())
    if not names:
        raise ValueError("Cache has no held-out episodes from the checkpoint")
    if smoke:
        names = rng.choice(names, size=min(2, count, len(names)), replace=False).tolist()
        count = len(names)

    selected = set(names)
    groups = episode_groups(dataset, (i for i, (episode, _) in enumerate(dataset.samples)
                                      if episode in selected))
    if selected - groups.keys():
        raise ValueError(f"No complete windows for: {', '.join(sorted(selected - groups.keys()))}")
    if count < len(groups):
        raise ValueError(f"--windows must be at least {len(groups)} to cover every held-out episode")

    # Guarantee coverage of each episode, then draw the remaining windows without replacement.
    chosen = {int(rng.choice(indices)) for indices in groups.values()}
    remaining = [i for indices in groups.values() for i in indices if i not in chosen]
    extra = min(count - len(chosen), len(remaining))
    chosen.update(rng.choice(remaining, size=extra, replace=False).tolist())
    return episode_groups(dataset, sorted(chosen))


def window_seed(seed, window, stream):
    # Use the same streams in every checkpoint and intervention arm.
    key = json.dumps((seed, *window, stream), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def donor_windows(windows, seed):
    if len(windows) < 2:
        return {}
    ordered = sorted(windows, key=lambda window: (window_seed(seed, window, "donor"), window))
    return dict(zip(ordered, ordered[1:] + ordered[:1]))


def attention_tv(before, after):
    """Return mean TV over solver evaluations and heads for each loop and action slot."""
    video = before[0][0]["video"]
    totals = torch.zeros(len(before[0]), video.shape[-2], device=video.device)
    for base_step, swapped_step in zip(before, after):
        for loop, (base, swapped) in enumerate(zip(base_step, swapped_step)):
            distance = (base["video"].float() - swapped["video"].float()).abs().sum(dim=-1)
            totals[loop] += 0.5 * distance.mean(dim=(0, 1))
    return totals / len(before)


@torch.inference_mode()
def evaluate_windows(policy, dataset, groups, batch_size, device, amp_dtype, seed, conditioning,
                     intervene=True):
    """intervene=False skips the donor swaps. It changes no reported quantity except
    by removing the sensitivity/read_change fields, and it cuts the cost by ~3x, which
    matters for per-window exports that only need the predictions."""
    windows = {}
    for batch in batches(dataset, groups, batch_size):
        for i, (episode, t) in enumerate(zip(batch["episode"], batch["t"].tolist())):
            # Fixed singleton kernel shapes avoid floating-point changes across loader batch sizes.
            sample = {key: value[i:i + 1] for key, value in batch.items()}
            tokens, memory = conditioning(sample)
            inputs = {key: sample[key] for key in ("proprio", "action", "action_now")}
            windows[episode, t] = (inputs, tokens.cpu(), memory.cpu())

    # Pair over the full evaluation set so a loader tail or a one-window episode can be swapped.
    donors = donor_windows(windows, seed) if intervene else {}
    results = {}
    for window in sorted(windows):
        sample, tokens, memory = windows[window]
        tokens, memory = tokens.to(device), memory.to(device)
        proprio = sample["proprio"].to(device)
        action = sample["action"][:, :policy.horizon]
        sampler_rng = torch.Generator().manual_seed(window_seed(seed, window, "sample"))
        flow_rng = torch.Generator().manual_seed(window_seed(seed, window, "flow"))
        latent = torch.randn((1, policy.horizon, policy.action_dim), generator=sampler_rng,
                             dtype=proprio.dtype).to(device)
        noise = torch.randn(action.shape, generator=flow_rng, dtype=action.dtype).to(device)
        tau = torch.rand(1, generator=flow_rng).to(device)

        row = {"target": action[0], "anchor": sample["action_now"][0]}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = policy.compute_loss(action.to(device), tokens, memory, proprio, reduction="none",
                                       noise=noise, tau=tau)
            baseline = policy.sample(tokens, memory, proprio, shape=latent,
                                     return_diagnostics=bool(donors))
            if donors:
                prediction, reads = baseline
                _, donor_tactile, donor_video = windows[donors[window]]
                for modality, z, mem in (("tactile", donor_tactile.to(device), memory),
                                         ("video", tokens, donor_video.to(device))):
                    swapped, swapped_reads = policy.sample(z, mem, proprio, shape=latent,
                                                          return_diagnostics=True)
                    row[modality] = swapped[0, :action.shape[1]].cpu()
                    row[f"{modality}_read_change"] = attention_tv(reads, swapped_reads).cpu()
                    del swapped_reads
                del reads, baseline
            else:
                prediction = baseline
        row["flow"] = loss[0].cpu()
        row["prediction"] = prediction[0, :action.shape[1]].cpu()
        results[window] = row
    return results


def r2(target, prediction):
    """Uniform average of per-action-channel R², as in the delta-action probe."""
    ss_res = ((target - prediction) ** 2).sum(axis=0)
    ss_tot = ((target - target.mean(axis=0)) ** 2).sum(axis=0)
    return float((1 - ss_res / (ss_tot + 1e-9)).mean())


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def summarize(results):
    """Score each action slot and the adjacent differences within its horizon prefix."""
    def stack(key):
        return torch.stack([row[key] for row in results.values()]).double().numpy()

    flow, prediction, target, anchor = (stack(key) for key in ("flow", "prediction", "target", "anchor"))
    modalities = ("tactile", "video")
    swaps = {m: (stack(m), stack(f"{m}_read_change")) for m in modalities
             if m in next(iter(results.values()))}
    adj_pred, adj_target = np.diff(prediction, axis=1), np.diff(target, axis=1)
    horizons = sorted({min(k, target.shape[1]) for k in (1, 8, 16)})
    rows = {}
    for horizon in horizons:
        idx = horizon - 1
        pred, true = prediction[:, idx], target[:, idx]
        delta = true - anchor
        adj_error = adj_variance = adj_nmse = None
        if idx:
            adj_error = float(np.square(adj_pred[:, :idx] - adj_target[:, :idx]).mean())
            # Center each ground-truth transition and action channel across windows.
            adj_variance = float(adj_target[:, :idx].var(axis=0).mean())
            adj_nmse = ratio(adj_error, adj_variance)

        metrics = {
            "flow_mse": float(flow[:, idx].mean()),
            "action_mse": float(((pred - true) ** 2).mean()),
            "action_r2": r2(true, pred),
            "delta_r2": r2(delta, pred - anchor),
            "zero_base": r2(delta, 0.0),
            "adjacent_diff_error": adj_error,
            "adjacent_diff_variance": adj_variance,
            "adjacent_diff_nmse": adj_nmse,
            "read_change": {},
        }
        scale = np.linalg.norm(pred - pred.mean(axis=0))
        for modality in modalities:
            sensitivity, read_change = None, None
            if modality in swaps:
                swapped, tv = swaps[modality]
                sensitivity = ratio(np.linalg.norm(pred - swapped[:, idx]), scale)
                read_change = tv[:, :, idx].mean(axis=0).tolist()
            metrics[f"{modality}_sensitivity"] = sensitivity
            metrics["read_change"][modality] = read_change
        rows[horizon] = metrics
    return float(flow.mean()), rows


def determinism_difference(first, second):
    if first.keys() != second.keys():
        return "window identities differ"
    for window, row in first.items():
        for key, value in row.items():
            other = second[window][key]
            if (value.shape != other.shape or value.dtype != other.dtype
                    or not torch.equal(value.contiguous().view(torch.uint8),
                                       other.contiguous().view(torch.uint8))):
                return f"{key} differs for {window[0]} t={window[1]}"
    return None


def prediction_hash(results):
    digest = hashlib.sha256()
    for window in sorted(results):
        prediction = results[window]["prediction"]
        digest.update(json.dumps((window, list(prediction.shape), str(prediction.dtype))).encode("utf-8"))
        digest.update(prediction.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def print_report(report):
    prefix = f"EVAL split={report['split']} k={report['k']} windows={report['windows']} seed={report['seed']}"
    print(f"{prefix} horizon=all flow_mse={report['flow_mse']:.9g}")
    for horizon, metrics in report["horizons"].items():
        for key, value in metrics.items():
            if key == "read_change":
                for modality, loops in value.items():
                    if loops is None:
                        print(f"{prefix} horizon={horizon} read_change_{modality}=NA")
                    else:
                        for loop, tv in enumerate(loops):
                            print(f"{prefix} horizon={horizon} read_change_{modality}[{loop}]={tv:.9g}")
            else:
                score = "NA" if value is None else f"{value:.9g}"
                print(f"{prefix} horizon={horizon} {key}={score}")

    print(f"prediction_sha256={report['prediction_sha256']}")
    print(f"Episode coverage {report['episodes']}/{report['split_episodes']} "
          f"| all_episodes_covered={report['all_episodes_covered']}")
    for name, count in report["episode_window_counts"].items():
        print(f"  episode={name} windows={count}")

    print(f"\n{'Horizon':>7}  {'Flow MSE':>11}  {'Action MSE':>11}  {'Action R2':>11}  "
          f"{'Delta R2':>11}  {'Zero-motion R2':>14}")
    for horizon, metrics in report["horizons"].items():
        scores = "  ".join(f"{metrics[key]:11.6g}" for key in ("flow_mse", "action_mse", "action_r2", "delta_r2"))
        print(f"{f't+{horizon}':>7}  {scores}  {metrics['zero_base']:14.6g}")


class SyntheticWindows:
    """Small conditioned windows that exercise the real policy and episode loader batching."""

    def __init__(self, dim):
        self.dim = dim
        self.files = {f"ep{i:03d}": None for i in range(20)}
        self.samples = [(episode, t) for episode in self.files for t in range(31, 95, 8)]

    def sample(self, index, *, load_cams=False):
        episode, t = self.samples[index]
        rng = torch.Generator().manual_seed(window_seed(0, (episode, t), "synthetic"))
        return {
            "episode": episode, "t": t,
            "action": torch.randn(HORIZON, ACTION_DIM, generator=rng),
            "action_now": torch.randn(ACTION_DIM, generator=rng),
            "proprio": torch.randn(RAW_PROPRIO_DIM, generator=rng),
            "tokens": torch.randn(6, self.dim, generator=rng),
            "memory": torch.randn(12, self.dim, generator=rng),
        }


def synthetic_policy():
    torch.manual_seed(0)
    norm = {f"{name}_{stat}": torch.full((dim,), val) for name, dim
            in (("proprio", PROPRIO_DIM), ("action", ACTION_DIM))
            for stat, val in (("mean", 0.0), ("std", 1.0))}
    kwargs = dict(dim=32, heads=4, n_loops=4, nfe=3, fusion="query", read_mode="refresh")
    policy = build_policy(norm, kwargs).eval()
    # Nonzero output and evidence heads make the predictions depend on both interventions.
    torch.nn.init.normal_(policy.model.out_proj.weight, std=0.1)
    torch.nn.init.normal_(policy.model.casr.out.weight, std=0.1)
    return policy, SyntheticWindows(kwargs["dim"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", type=Path, help="normalized policy checkpoint")
    source.add_argument("--synthetic", action="store_true", help="use synthetic conditioned windows on CPU")
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="episode directory or quoted NPZ glob")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--windows", type=int, default=128, help="window budget across the split (default 128)")
    parser.add_argument("--seed", type=int, default=0, help="window, flow and sampler seed (default 0)")
    parser.add_argument("--bs", type=int, default=2, help="window loading batch size (default 2)")
    parser.add_argument("--check-determinism", action="store_true",
                        help="compare per-window outputs bitwise with --bs 2 and --bs 5")
    parser.add_argument("--json", type=Path, help="write a JSON report to this path")
    parser.add_argument("--smoke", action="store_true", help="use one window each from up to two held-out episodes")
    args = parser.parse_args()
    if min(args.windows, args.bs) < 1 or not 0 <= args.seed < 2 ** 64:
        parser.error("--windows and --bs must be positive and --seed must be a nonnegative 64-bit integer")
    if args.json is not None and args.json.exists():
        parser.error(f"JSON report already exists: {args.json}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if not args.synthetic and torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif args.smoke or args.synthetic:
        torch.set_num_threads(min(4, torch.get_num_threads()))

    with ExitStack() as stack:
        try:
            if args.synthetic:
                policy, dataset = synthetic_policy()
                episodes, config_hash = dataset.files, None
            else:
                checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
                policy = load_policy(checkpoint)
                episodes, config_hash = checkpoint["episodes"], checkpoint.get("config_hash")
                dataset = EpisodeDataset(args.cache)
                stack.callback(dataset.close)

            _, val, test = split_names(episodes)
            names = val if args.split == "val" else test
            groups = held_out_windows(dataset, names, args.windows, np.random.default_rng(args.seed), args.smoke)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))

        metadata = {"config_hash": config_hash, "fusion": policy.model.casr.fusion,
                    "read_mode": policy.model.read_mode, "n_loops": policy.model.n_loops}
        window_counts = {name: len(groups.get(name, ())) for name in sorted(names)}
        windows = sum(window_counts.values())
        print(f"Evaluating {args.split} | {windows} windows across {len(groups)} episodes "
              f"| seed {args.seed} | {device}", flush=True)
        print(" ".join(f"{key}={value if value is not None else 'unrecorded'}"
                       for key, value in metadata.items()), flush=True)
        if args.synthetic:
            def conditioning(batch):
                return batch["tokens"].to(device), batch["memory"].to(device)
        else:
            tokenizer = FrozenTactileTokenizer(checkpoint["tokenizer"]).to(device)
            video = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
            try:
                load_video_head(video, checkpoint)
            except ValueError as exc:
                parser.error(str(exc))
            video.to(device)

            def conditioning(batch):
                return encode_conditioning(tokenizer, video, dataset, batch, device)

        policy.eval().to(device)

        def run(bs):
            return evaluate_windows(policy, dataset, groups, bs, device, amp_dtype, args.seed, conditioning)

        results = None
        if args.check_determinism:
            try:
                first, second = run(2), run(5)
            except RuntimeError as exc:
                print(f"FAIL determinism | --bs 2 vs --bs 5 | {exc}", flush=True)
                return 1
            mismatch = determinism_difference(first, second)
            if mismatch:
                print(f"FAIL determinism | --bs 2 vs --bs 5 | {mismatch}", flush=True)
                return 1
            print(f"PASS determinism | --bs 2 vs --bs 5 | {windows} bit-identical per-window outputs",
                  flush=True)
            results = {2: first, 5: second}.get(args.bs)
        if results is None:
            results = run(args.bs)

    flow_mse, horizons = summarize(results)
    report = {**metadata, "split": args.split, "seed": args.seed, "windows": windows,
              "episodes": len(groups), "split_episodes": len(names),
              "episode_window_counts": window_counts, "all_episodes_covered": all(window_counts.values()),
              "k": policy.model.n_loops, "smoke": args.smoke, "synthetic": args.synthetic,
              "flow_mse": flow_mse, "horizons": horizons, "prediction_sha256": prediction_hash(results)}
    if args.check_determinism:
        report["determinism"] = {"pass": True, "batch_sizes": [2, 5]}
    print_report(report)
    if args.json is not None:
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        try:
            with args.json.open("x") as output:
                output.write(serialized)
        except FileExistsError:
            parser.error(f"JSON report already exists: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
