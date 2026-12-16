"""Training-only state/command lag diagnostic and a two-frame state Ridge control.

No lag is used to shift a label. The linear predictor always receives the current
state and its backward difference over exactly one decision interval (DEC frames).
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import (EpisodeBootstrap, error_report, save_arrays, save_json,
                                        window_errors, window_metadata)
from scripts.eval_baselines import collect_numeric, probe, replay_training
from scripts.summarize_sampling import check_aligned
from scripts.train_policy import json_hash
from tacloop.data import DEFAULT_CACHE, DEC, HORIZON, EpisodeDataset


def state_history(dataset, indices, audit=False):
    """Return features in input order. Only the separate training diagnostic reads actions."""
    features = np.empty((len(indices), 16), dtype=np.float64)
    groups = {}
    for i, idx in enumerate(indices):
        ep, t = dataset.samples[idx]
        if t < max(DEC, HORIZON):
            raise ValueError("Insufficient state history")
        groups.setdefault(ep, []).append((i, t))
    lags = np.arange(HORIZON + 1)
    sums = []
    for ep, pairs in groups.items():
        rows, t = np.array(pairs, dtype=np.int64).T
        with np.load(dataset.files[ep], allow_pickle=False) as archive:
            s = archive["state"].astype(np.float64)
            features[rows, :8] = s[t]
            features[rows, 8:] = s[t] - s[t - DEC]
            if audit:
                commands = archive["action"].astype(np.float64)
                sums.append(np.square(s[t, None] - commands[t[:, None] - lags]).sum(0))
    if not audit:
        return features, None
    report = {"lags_frames": lags.tolist(), "episodes": len(groups), "windows": len(indices),
              "comparison": "state[t] vs action[t-lag], training set only"}
    for group, cols in (("joints", slice(0, 7)), ("gripper", slice(7, 8))):
        energy = np.stack(sums)[:, :, cols].mean(-1)
        rmse = np.sqrt(energy.sum(0) / len(indices))
        report[group] = {"rmse": rmse.tolist(), "best_lag_frames": int(rmse.argmin()),
                         "best_per_episode_counts": np.bincount(energy.argmin(1), minlength=len(lags)).tolist()}
    return features, report


def evaluate(dataset, baseline):
    meta = json.loads((baseline / "baseline.json").read_text())
    with np.load(baseline / "baseline.npz", allow_pickle=False) as arrays:
        base = dict(arrays)
    splits = dict(zip(("train", "val", "test"), dataset.episode_splits()))
    if meta["split"] != "val" or any(json_hash(sorted(v)) != meta["split_sha256"][k]
                                     for k, v in splits.items()):
        raise ValueError("Require the original validation split")
    train, val, _ = dataset.split_indices()
    select = {dataset.samples[i]: i for i in val}
    keys = list(zip(base["episode"], base["t"]))
    held = [select[key] for key in keys]
    spec = meta["matched"]
    matched, replay = replay_training(dataset, train, spec["steps"], spec["batch_size"], spec["seed"])
    if replay["ordered_windows_sha256"] != spec["ordered_windows_sha256"]:
        raise ValueError("Exposure mismatch")
    rows = {i: row for row, i in enumerate(train)}
    training, lag = state_history(dataset, train, audit=True)
    x, y, _ = collect_numeric(dataset, train)
    x_val, target, anchor = collect_numeric(dataset, held)
    held_x, _ = state_history(dataset, held)
    np.testing.assert_array_equal(training[:, :8], x[:, :8])
    np.testing.assert_array_equal(held_x[:, :8], x_val[:, :8])
    check_aligned(base, {"true": target, "anchor": anchor}, fields=("true", "anchor"))
    identity = window_metadata(keys, target, anchor)
    if any(meta[k] != v for k, v in identity.items()):
        raise ValueError("Changed baseline identity")
    boot = EpisodeBootstrap(base["episode"], meta["bootstrap"]["draws"], meta["bootstrap"]["seed"])
    refs = {k: window_errors(base[k], target) for k in ("hold", "hold_state")}
    methods = {}
    preds = {}
    for label, idx in (("matched", [rows[i] for i in matched]), ("full", slice(None))):
        current = base["ridge_state_" + label]
        np.testing.assert_allclose(probe(x[idx, :8], y[idx], x_val[:, :8]), current, rtol=1e-7, atol=1e-9)
        pred = probe(training[idx], y[idx], held_x)
        preds[label] = pred
        methods[label] = error_report(window_errors(pred, target), boot, **refs,
                                      ridge_state=window_errors(current, target))
    report = {**identity, "split": "val", "seed": meta["seed"], "bootstrap": boot.metadata,
              "features": f"state[t] and state[t]-state[t-{DEC}]", "lambda": 0.01,
              "matched": replay, "full": meta["full"], "lag": lag, "methods": methods}
    return report, {"episode": base["episode"], "t": base["t"], "true": target, "anchor": anchor, **preds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="AUD-08 baseline directory")
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--dump", type=Path)
    args = parser.parse_args()
    if any(p and p.exists() for p in (args.json, args.dump)):
        parser.error("Output exists, choose new paths")
    with closing(EpisodeDataset(args.cache)) as dataset:
        report, arrays = evaluate(dataset, args.root)
    save_arrays(args.dump, **arrays)
    save_json(args.json, report)


if __name__ == "__main__":
    main()
