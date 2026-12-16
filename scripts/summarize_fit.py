"""Verify the predeclared eight-episode absolute-action fit test and its controls."""

import argparse
import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import EpisodeBootstrap, error_report, save_json, window_errors
from scripts.eval_baselines import collect_numeric, probe
from scripts.eval_policy import held_out_windows
from scripts.summarize_sampling import check_aligned, draw_rmse, load_draws, sampling_report
from scripts.train_policy import json_hash
from tacloop.data import DEFAULT_CACHE, EpisodeDataset

TRAIN = ["ep001", "ep002", "ep003", "ep004", "ep005", "ep007", "ep008", "ep009"]
SCHEDULE = {"fit_all": ("train-subset", 4291, [0]),
            "fit_128": ("train-subset", 128, list(range(8))),
            "val_128": ("val", 128, list(range(8)))}


def require_fields(record, **expected):
    for name, value in expected.items():
        if record.get(name) != value:
            raise ValueError(f"Wrong {name}: expected {value}, found {record.get(name)}")


def verify_manifest(manifest, reference, dataset):
    """Reject other train budgets, model variants, normalizer splits or episode choices."""
    require_fields(manifest, **{key: reference[key] for key in
                   ("splits", "tokenizer_sha256", "policy_kwargs", "parameters", "seed")})
    require_fields(manifest["effective_args"], steps=6492, bs=8, lr=3e-4, seed=0, episodes_train=8,
                   fusion="query", read_mode="fixed", n_loops=4, smoke=False)
    require_fields(manifest["used_episodes"], train=TRAIN)
    require_fields(manifest["sampling"], batch_size=8, batches_per_epoch=541)
    for split, names in zip(("train", "val", "test"), dataset.episode_splits()):
        require_fields(manifest["splits"][split], episodes=sorted(names), sha256=json_hash(sorted(names)))
    train = [i for i, (ep, _) in enumerate(dataset.samples) if ep in TRAIN]
    if not set(TRAIN) <= set(manifest["splits"]["train"]["episodes"]) or len(train) != 4291:
        raise ValueError("Incomplete or out-of-split fit set")
    return train


def check_subset(full, subset):
    """Re-encoding a smaller group must not change any prediction at draw zero."""
    rows = {key: i for i, key in enumerate(zip(full["episode"], full["t"]))}
    keys = list(zip(subset["episode"], subset["t"]))
    if not set(keys) <= rows.keys():
        raise ValueError("Subset contains an untrained window")
    selected = [rows[k] for k in keys]
    check_aligned({k: full[k][selected] for k in ("episode", "t", "true", "anchor")}, subset)
    if not np.array_equal(full["pred"][0, selected], subset["pred"][0]):
        raise ValueError("Draw zero differs between the training subset and full training set")


def fit_gate(data, bootstrap):
    """Only single-start, raw t+1 joint RMSE on the complete TRAIN set decides the gate."""
    def per_window(action):
        return np.square(action[:, :7].astype(np.float64) - data["true"][:, 0, :7]).mean(1)

    hold = per_window(data["anchor"])
    policy = per_window(data["pred"][0, :, 0])

    def score(idx):
        h, p = float(hold[idx].mean()) ** .5, float(policy[idx].mean()) ** .5
        return {"hold_rmse": h, "policy_rmse": p, "ratio": p / h if h else None, "passed": p < h}

    return {**score(slice(None)), "vs_hold": bootstrap.paired(hold, policy),
            "by_episode": {ep: score(data["episode"] == ep) for ep in np.unique(data["episode"])}}


def summarize(root, run, reference, dataset):
    manifest = json.loads((run / "manifest.json").read_text())
    train = verify_manifest(manifest, json.loads(reference.read_text()), dataset)
    digest = hashlib.sha256()
    with (run / "policy.pt").open("rb") as handle:
        for part in iter(lambda: handle.read(2**20), b""):
            digest.update(part)
    with np.load(root / "baseline.npz", allow_pickle=False) as baseline:
        val = {k: baseline[k] for k in ("episode", "t", "true", "anchor", "hold_state")}
    train_x, train_y, train_now = collect_numeric(dataset, train)
    report = {"config_hash": manifest["config_hash"], "checkpoint_sha256": digest.hexdigest(),
              "steps": 6492, "epochs": 12, "train_seed": 0, "train_episodes": TRAIN,
              "primary": "fit_all, draw 0, t+1 raw joint RMSE < command hold",
              "ridge": "State at t, fit only on the 4291 in-sample training decisions, lambda 0.01",
              "normalization": "original 174 training episodes", "results": {}}
    for name, (split, count, seeds) in SCHEDULE.items():
        meta, data = load_draws(root / "fit_local" / name, "fixed")
        names = TRAIN if split == "train-subset" else manifest["splits"]["val"]["episodes"]
        require_fields(meta, config_hash=manifest["config_hash"], checkpoint_sha256=digest.hexdigest(),
                       step=6492, nfe=10, n_loops=4, fusion="query", train_read_mode="fixed",
                       split=split, split_sha256=json_hash(sorted(names)), windows=count,
                       seed=0, train_seed=0, sampler_seeds=seeds)
        if name == "fit_all":
            indices, x, y, now = train, train_x, train_y, train_now
            full = data
        else:
            groups = held_out_windows(dataset, names, count, np.random.default_rng(0), False)
            indices = sorted(i for group in groups.values() for i in group)
            x, y, now = collect_numeric(dataset, indices)
            if name == "fit_128":
                check_subset(full, data)
            else:
                check_aligned(val, data)
                if not np.array_equal(val["hold_state"], np.broadcast_to(x[:, None, :8], y.shape)):
                    raise ValueError("State mismatch against the original validation baseline")
        episodes, times = zip(*(dataset.samples[i] for i in indices))
        check_aligned(dict(episode=episodes, t=times, true=y, anchor=now), data)
        boot = EpisodeBootstrap(episodes)
        refs = {"hold": window_errors(np.broadcast_to(now[:, None], y.shape), y),
                "hold_state": window_errors(np.broadcast_to(x[:, None, :8], y.shape), y),
                "ridge_state_8ep": window_errors(probe(train_x[:, :8], train_y, x[:, :8]), y)}
        stats = sampling_report(data["pred"], y, boot, **refs)
        for h in ("1", "8", "16"):
            np.testing.assert_allclose(stats["first_draw"][h]["all"]["mse"],
                                       meta["first_horizons"][h]["action_mse"], rtol=1e-11)
        if name == "fit_all":
            report["gate"] = fit_gate(data, boot)
            np.testing.assert_allclose(stats["first_draw"]["1"]["joints"]["rmse"],
                                       report["gate"]["policy_rmse"], rtol=1e-12)
        report["results"][name] = {
            "metadata": meta, "bootstrap": boot.metadata, "draw_rmse": draw_rmse(data["pred"], y),
            "references": {k: error_report(v, boot, hold=refs["hold"]) for k, v in refs.items()},
            "policy": stats,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="directory containing baseline.npz and fit_local")
    parser.add_argument("--run", type=Path, required=True, help="training directory with manifest and checkpoint")
    parser.add_argument("--reference", type=Path, default=Path("runs/mech_C/manifest.json"))
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.json.exists():
        parser.error("Output exists, choose a new path")
    with closing(EpisodeDataset(args.cache)) as dataset:
        report = summarize(args.root, args.run, args.reference, dataset)
    save_json(args.json, report)
    print(json.dumps(report["gate"], indent=2))


if __name__ == "__main__":
    main()
