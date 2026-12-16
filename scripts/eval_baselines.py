"""Compare action hold, measured-state hold and train-only linear probes.

The primary probes use the eight state channels at t. Also fit the policy's full
16-D proprioceptive features (the historical eval_baselines input). Match the
training exposure exactly via train_policy.batches, including short tail batches.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import (EpisodeBootstrap, error_report, percentile, save_arrays,
                                        save_json, window_errors, window_metadata)
from scripts.eval_policy import held_out_windows, r2
from scripts.train_policy import batches, episode_groups, json_hash
from tacloop.data import DEFAULT_CACHE, HORIZON, EpisodeDataset
from tacloop.normalization import proprio_features

HORIZONS = (1, 8, 16)


def collect_numeric(dataset, indices):
    """Mirror EpisodeDataset.sample without opening image members or loading future proprio."""
    episodes = {}
    for row, i in enumerate(indices):
        episode, t = dataset.samples[i]
        episodes.setdefault(episode, []).append((row, t))
    features = np.empty((len(indices), 16), dtype=np.float64)
    action = np.empty((len(indices), HORIZON, 8), dtype=np.float64)
    anchor = np.empty((len(indices), 8), dtype=np.float64)
    for episode, pairs in episodes.items():
        rows, t = np.array(pairs, dtype=np.int64).T
        with np.load(dataset.files[episode], allow_pickle=False) as data:
            raw = np.column_stack((data["state"][t], data["pose"][t], data["grip"][t]))
            commands = data["action"].astype(np.float32, copy=False)
        features[rows] = proprio_features(torch.from_numpy(raw.astype(np.float32))).numpy()
        action[rows] = commands[t[:, None] + np.arange(1, HORIZON + 1)]
        anchor[rows] = commands[t]
    if not all(np.isfinite(a).all() for a in (features, action, anchor)):
        raise ValueError("Non-finite action or proprio in numeric cache")
    return features, action, anchor


def replay_training(dataset, indices, steps, batch_size, seed):
    """Use the real sampler with lightweight indices in place of image samples."""
    if min(steps, batch_size, len(indices)) < 1:
        raise ValueError("Require positive steps, batch size and training windows")
    groups = episode_groups(dataset, indices)
    index_only = SimpleNamespace(sample=lambda i, *, load_cams: i)
    selected = []
    remaining = steps
    epoch = 0
    while remaining:
        generator = torch.Generator().manual_seed((seed + epoch) % 2**64)
        stream = batches(index_only, groups, batch_size, shuffle=True, generator=generator)
        for batch in islice(stream, remaining):
            selected.extend(batch.tolist())
            remaining -= 1
        epoch += 1
    keys = [dataset.samples[i] for i in selected]
    counts = Counter(ep for ep, t in keys)
    digest = hashlib.sha256(json.dumps(list(counts.items())).encode()).hexdigest()
    return selected, {"steps": steps, "batch_size": batch_size, "seed": seed,
                      "windows": len(keys), "episodes": len(counts),
                      "order_counts": list(counts.items()), "order_hash": digest[:16],
                      "ordered_windows_sha256": json_hash(keys)}


def fit_ridge(X, y, lam=1e-2):
    """Original train-only scaling and penalty, including the intercept."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], axis=1)
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ y)
    return mu, sd, W


def apply_ridge(X, params):
    mu, sd, W = params
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], axis=1)
    return Z @ W


def probe(train, targets, held):
    params = fit_ridge(train, targets.reshape(len(train), -1))
    return apply_ridge(held, params).reshape(len(held), HORIZON, 8)


def bootstrap_ci(episodes, values, n=2000, seed=0):
    """Legacy episode-macro interval. The primary report also provides pooled-window CIs."""
    boot = EpisodeBootstrap(episodes, n, seed)
    return tuple(percentile(boot.means(values, equal_episodes=True)))


def legacy_metrics(target, hold, pred, boot):
    rows = {}
    for k in HORIZONS:
        y, p, a = [x[:, k - 1] for x in (target, pred, hold)]
        err_probe, err_hold = [np.square(x - y).mean(1) for x in (p, a)]
        ci = percentile(boot.means(err_hold - err_probe, equal_episodes=True))
        rows[k] = {"probe_r2": r2(y, p), "hold_r2": r2(y, a),
                   "probe_mse": float(err_probe.mean()), "hold_mse": float(err_hold.mean()),
                   "gain_hold_minus_probe_ci95": ci, "probe_beats_hold": bool(ci[0] > 0)}
    return rows


def evaluate(dataset, args):
    train, _, _ = dataset.split_indices()
    splits = dict(zip(("train", "val", "test"), dataset.episode_splits()))
    groups = held_out_windows(dataset, splits[args.split], args.windows, np.random.default_rng(args.seed), False)
    held = sorted(i for indices in groups.values() for i in indices)
    keys = [dataset.samples[i] for i in held]
    episodes, times = zip(*keys)
    selected, exposure = replay_training(dataset, train, args.train_steps, args.train_bs, args.train_seed)
    row = {i: n for n, i in enumerate(train)}
    matched = np.asarray([row[i] for i in selected])
    train_x, train_y, train_now = collect_numeric(dataset, train)
    x, y, now = collect_numeric(dataset, held)
    boot = EpisodeBootstrap(episodes, args.bootstrap, args.seed)
    print(f"Training {len(train)} full, {len(matched)} matched, order {exposure['order_hash']}, "
          f"evaluation {len(held)} windows", file=sys.stderr, flush=True)
    preds = {"hold": np.broadcast_to(now[:, None], y.shape),
             "hold_state": np.broadcast_to(x[:, None, :8], y.shape)}
    for label, idx in (("matched", matched), ("full", slice(None))):
        for name, width in (("state", 8), ("proprio", 16)):
            preds[f"ridge_{name}_{label}"] = probe(train_x[idx, :width], train_y[idx], x[:, :width])

    # Retain the former CLI, random-limited probe and its episode-macro CI for comparison.
    size = min(len(train), args.train_limit)
    legacy = (np.random.default_rng(args.seed).choice(len(train), size=size, replace=False)
              if size < len(train) else slice(None))
    preds["legacy_probe"] = probe(train_x[legacy], train_y[legacy], x)
    errors = {name: window_errors(pred, y) for name, pred in preds.items()}
    report = {**window_metadata(keys, y, now), "split": args.split, "seed": args.seed,
              "split_sha256": {s: json_hash(sorted(names)) for s, names in splits.items()},
              "matched": exposure, "full": {"windows": len(train), "episodes": len(splits["train"])},
              "ridge": {"lambda": 0.01, "state": "state[t,0:8]", "proprio": "proprio_features at t"},
              "train_state_action_rmse": np.sqrt(np.square(train_x[:, :8] - train_now).mean(0)).tolist(),
              "bootstrap": boot.metadata, "train_windows": size,
              "horizons": legacy_metrics(y, preds["hold"], preds["legacy_probe"], boot),
              "legacy_note": "train_windows and horizons use train-limit, 16 features and equal-episode CI",
              "methods": {name: error_report(err, boot, hold=errors["hold"], hold_state=errors["hold_state"])
                          for name, err in errors.items()}}
    save_arrays(args.dump, episode=np.asarray(episodes), t=np.asarray(times), true=y, anchor=now, **preds)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-limit", type=int, default=20000, help="legacy probe only")
    ap.add_argument("--train-steps", type=int, default=1500)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dump", type=Path)
    args = ap.parse_args()
    if min(args.windows, args.train_limit, args.bootstrap, args.train_steps, args.train_bs) < 1:
        ap.error("Window, bootstrap, training and batch counts must be positive")
    if any(path and path.exists() for path in (args.json, args.dump)):
        ap.error("Output exists, choose fresh paths")
    with closing(EpisodeDataset(args.cache)) as dataset:
        save_json(args.json, evaluate(dataset, args))


if __name__ == "__main__":
    main()
