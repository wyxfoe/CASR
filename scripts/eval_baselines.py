"""Hold baseline and state-only linear probe on the same held-out windows.

Purpose: give the four policies something to beat. If a zero-training linear map
from proprioception already predicts the action better, an action R2 of 0.74 says
nothing about the architecture. Everything is fitted on the training split only.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_policy import held_out_windows
from tacloop.data import DEFAULT_CACHE, HORIZON, EpisodeDataset
from tacloop.normalization import proprio_features
from tacloop.splits import split_names

HORIZONS = (1, 8, 16)


def r2(target, prediction):
    ss_res = ((target - prediction) ** 2).sum(axis=0)
    ss_tot = ((target - target.mean(axis=0)) ** 2).sum(axis=0)
    return float((1 - ss_res / (ss_tot + 1e-9)).mean())


def collect(dataset, indices, limit, seed):
    rng = np.random.default_rng(seed)
    idx = indices if len(indices) <= limit else rng.choice(indices, size=limit, replace=False)
    P, A, N = [], [], []
    for i in idx:
        s = dataset.sample(int(i), load_cams=False)
        P.append(proprio_features(s["proprio"][None]).numpy()[0])
        A.append(s["action"].numpy())
        N.append(s["action_now"].numpy())
    return (np.stack(P).astype(np.float64), np.stack(A).astype(np.float64),
            np.stack(N).astype(np.float64))


def fit_ridge(X, y, lam=1e-2):
    """Closed-form ridge with an intercept, fitted on the training split only."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], axis=1)
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ y)
    return mu, sd, W


def apply_ridge(X, params):
    mu, sd, W = params
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], axis=1)
    return Z @ W


def bootstrap_ci(episodes, values, n=2000, seed=0):
    """Episode-level bootstrap that keeps how many times each episode was drawn.

    The previous version used np.isin to build the mask, which collapses repeated
    draws to one appearance and therefore under-states the variance. Here the
    multiplicity is kept explicitly as a count per episode.
    """
    uniq, inv = np.unique(np.asarray(episodes), return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq))
    per_episode = np.bincount(inv, weights=np.asarray(values), minlength=len(uniq)) / counts
    rng = np.random.default_rng(seed)
    stats = np.empty(n)
    for i in range(n):
        draw = np.bincount(rng.integers(0, len(uniq), size=len(uniq)), minlength=len(uniq))
        stats[i] = (per_episode * draw).sum() / draw.sum()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-limit", type=int, default=20000)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    dataset = EpisodeDataset(args.cache)
    tr, _, _ = dataset.split_indices()
    _, val_names, test_names = dataset.episode_splits()
    names = sorted(val_names if args.split == "val" else test_names)
    groups = held_out_windows(dataset, names, args.windows,
                              np.random.default_rng(args.seed), False)
    held = sorted(i for idx in groups.values() for i in idx)
    episodes = np.array([dataset.samples[i][0] for i in held])

    Xtr, Atr, _ = collect(dataset, tr, args.train_limit, args.seed)
    Xte, Ate, Nte = collect(dataset, held, 10 ** 9, args.seed)

    report = {"split": args.split, "windows": len(held), "train_windows": len(Xtr),
              "episodes": int(len(set(episodes))), "horizons": {}}
    for k in HORIZONS:
        ytr, yte = Atr[:, k - 1], Ate[:, k - 1]
        params = fit_ridge(Xtr, ytr)
        pred = apply_ridge(Xte, params)
        hold = Nte
        err_probe = np.square(pred - yte).mean(1)
        err_hold = np.square(hold - yte).mean(1)
        lo, hi = bootstrap_ci(episodes, err_hold - err_probe, seed=args.seed)
        report["horizons"][k] = {
            "probe_r2": r2(yte, pred), "hold_r2": r2(yte, hold),
            "probe_mse": float(err_probe.mean()), "hold_mse": float(err_hold.mean()),
            "gain_hold_minus_probe_ci95": [lo, hi],
            "probe_beats_hold": bool(lo > 0),
        }
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    dataset.close()


if __name__ == "__main__":
    main()
