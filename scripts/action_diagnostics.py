"""Paired raw-action diagnostics. None of the training or eval_policy scores change."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


CHANNELS = {"joints": slice(0, 7), "gripper": slice(7, 8), "all": slice(0, 8)}
HORIZONS = {"1": slice(0, 1), "8": slice(7, 8), "16": slice(15, 16), "chunk": slice(None)}


def save_json(path, report):
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path:
        with Path(path).open("x") as handle:
            handle.write(data)
    else:
        print(data, end="")


def save_arrays(path, **fields):
    if path:
        with Path(path).open("xb") as handle:
            np.savez_compressed(handle, **fields)


def window_metadata(keys, target, anchor):
    """Hash the exact row order, target chunk and hold reference independently."""
    keys = [(str(e), int(t)) for e, t in keys]
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError("Expected distinct window keys")
    if target.shape != (len(keys), 16, 8) or anchor.shape != (len(keys), 8):
        raise ValueError("Expected 16 future actions and the current command for each window")
    if not np.isfinite(target).all() or not np.isfinite(anchor).all():
        raise ValueError("Non-finite target or anchor")
    hashes = {name + "_sha256": hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()
              for name, a in (("target", target), ("anchor", anchor))}
    counts = Counter(e for e, _ in keys)
    return {"windows": len(keys), "episodes": len(counts), "episode_window_counts": dict(counts),
            "windows_sha256": hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest(),
            **hashes}


class EpisodeBootstrap:
    """Draw whole episodes with replacement. Both arms use every draw identically.

    The primary mean is over windows, including duplicates from repeated episodes.
    Equal weighting of episode means is available for the legacy probe report.
    """

    def __init__(self, episodes, n=2000, seed=0):
        names, inv = np.unique(episodes, return_inverse=True)
        if not len(names) or n < 1 or inv.ndim != 1:
            raise ValueError("Need episodes and a positive bootstrap count")
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, len(names), size=(n, len(names)))
        counts = np.zeros((n, len(names)), dtype=np.int64)
        np.add.at(counts, (np.arange(n)[:, None], draw), 1)
        self.counts = counts
        self.inv = inv
        self.sizes = np.bincount(inv)
        self.totals = counts @ self.sizes
        self.metadata = {"unit": "episode", "draws": n, "seed": seed,
                         "interval": "percentile 95%", "weighting": "pooled windows within draw",
                         "gain": "reference MSE minus candidate MSE"}

    def means(self, values, *, equal_episodes=False):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self.inv.shape or not np.isfinite(values).all():
            raise ValueError("Expected one finite value per window")
        sums = np.bincount(self.inv, weights=values)
        if equal_episodes:
            return self.counts @ (sums / self.sizes) / len(sums)
        return self.counts @ sums / self.totals

    def paired(self, reference, candidate):
        diff = reference - candidate
        return {"gain_mse": float(diff.mean()), "ci95": percentile(self.means(diff))}


def percentile(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def window_errors(prediction, target):
    """Per-window MSE, optionally averaged over repeated latent draws before bootstrap."""
    pred = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.ndim == 3:
        pred = pred[None]
    if (pred.ndim != 4 or pred.shape[0] == 0 or pred.shape[1:] != target.shape
            or target.shape[1:] != (16, 8) or not np.isfinite(pred).all() or not np.isfinite(target).all()):
        raise ValueError("Expected finite predictions [seeds, windows, 16, 8] aligned with targets")
    sq = np.square(pred - target).mean(axis=0)
    return {h: {g: sq[:, span, channels].mean((1, 2)) for g, channels in CHANNELS.items()}
            for h, span in HORIZONS.items()}


def error_report(errors, bootstrap, **references):
    report = {}
    for h, groups in errors.items():
        report[h] = {}
        for group, values in groups.items():
            mse = float(values.mean())
            row = {"mse": mse, "rmse": mse ** 0.5}
            for name, ref in references.items():
                row["vs_" + name] = bootstrap.paired(ref[h][group], values)
            report[h][group] = row
    return report
