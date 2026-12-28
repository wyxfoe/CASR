"""FR3 paper panel. Reconstruct t+1...t+16 labels from the original LeRobot actions."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.report_vt_baselines_common import (
    POLICIES, SEEDS, TASKS, audit_training, digest, match_orders, moments, record, require, sha, split,
)


INDEX = "0834bfc531eb9a550c7133a831010ba208aa74278ee66d107bb1bb964743e53f"
# Device-specific cohorts are fixed, including both available full CASR panels.
HISTORY = (
    ("dit02", "", "vision", "Vision", "RTX 5090"),
    ("dit02", "", "parallel", "Parallel", "RTX 5090"),
    ("dit02", "", "query", "CASR", "RTX 5090"),
    ("space01", "full", "vision", "Vision", "H20"),
    ("time01", "full", "parallel", "Parallel", "H20"),
    ("time01", "full", "query", "CASR", "H20"),
    ("time01", "time_mean", "parallel", "Parallel", "H20"),
    ("time01", "time_mean", "query", "CASR", "H20"),
)


@dataclass(frozen=True)
class Reference:
    ids: np.ndarray
    target: np.ndarray
    train_count: int
    split_hash: str
    stats: dict | None


def valid_times(lo, hi):
    """Original decision grid, 32 observations inside the segment plus 16 actions."""
    return np.arange(31 + 8 * ((lo+7)//8), hi-16, 8, dtype=np.int64)


def references(root: Path, data: Path, *, with_train=False):
    import pyarrow.parquet as pq

    require(sha(root / "index.json") == INDEX, "FR3 index is not dit02")
    idx = record(root / "index.json")
    subsets = split([f"ep{i:03d}" for i in range(218)])
    require(idx["split"] == subsets and set(idx["records"]) == set(subsets["train"] + subsets["val"])
            and [idx[k] for k in ("history", "horizon", "stride")] == [32, 16, 8],
            "FR3 split/grid mismatch")
    ids, target = defaultdict(list), defaultdict(list)
    train = defaultdict(int)
    states, commands = defaultdict(list), defaultdict(list)
    for subset in ("train", "val"):
        for name in subsets[subset]:
            rec = idx["records"][name]
            ep = int(name[2:])
            require(rec["split"] == subset, "Unexpected FR3 partition")
            if subset == "val" or with_train:
                group, index = ("lt", ep) if ep < 20 else ("long", ep-20)
                path = data / f"{group}_lerobot_v21/data/chunk-000/episode_{index:06d}.parquet"
                tab = pq.ParquetFile(path).read(columns=["frame_index", "action", "observation.state"], use_threads=False)
                np.testing.assert_array_equal(tab["frame_index"].to_numpy(), np.arange(rec["frames"]))
                action = tab["action"].combine_chunks().values.to_numpy().reshape(len(tab), 8).astype("f")
                state = tab["observation.state"].combine_chunks().values.to_numpy().reshape(len(tab), 8).astype("f")
                require(np.isfinite(action).all() and np.isfinite(state).all(), path)
            for task, lo, hi in zip(TASKS, rec["bounds"], rec["bounds"][1:]):
                ts = valid_times(lo, hi)
                if subset == "train":
                    train[task] += len(ts)
                    if with_train:
                        states[task].append(state[ts])
                        commands[task].append(action[ts[:, None]+np.arange(1, 17)])
                else:
                    ids[task].extend((ep, t) for t in ts)
                    target[task].append(action[ts[:, None] + np.arange(1, 17)])
    refs = {}
    for task in TASKS:
        stats = moments(np.concatenate(states[task]), np.concatenate(commands[task])) if with_train else None
        ref = Reference(np.array(ids[task]), np.concatenate(target[task]), train[task], digest(subsets), stats)
        require(train[task] == idx["totals"]["train"][task]["windows"] and
                len(ref.ids) == idx["totals"]["val"][task]["windows"], "Wrong FR3 window count")
        for cohort in ("dit02", "space01", "time01"):
            with np.load(root / "models" / cohort / task / "validation.npz", allow_pickle=False) as bank:
                np.testing.assert_array_equal(bank["ids"], ref.ids)
                np.testing.assert_array_equal(bank["target"], ref.target)
        refs[task] = ref
    return refs


def raw_errors(pred, target, draws):
    """Return raw unscaled SSE by draw, window and output channel."""
    if pred.ndim == 3:
        pred = pred[None]
    require(pred.shape == (draws, len(target), 16, 8) and target.shape == (len(target), 16, 8)
            and np.isfinite(pred).all() and np.isfinite(target).all(), "Invalid FR3 prediction range")
    return (pred.astype(np.float64) - target[None]) ** 2


def sse_counts(squared):
    joint, grip = squared[..., :7], squared[..., 7]
    a, b = float(joint.sum()), float(grip.sum())
    return dict(joint_sse_rad2=a, joint_n=joint.size, grip_sse=b, grip_n=grip.size,
                joint_mrad=1000*np.sqrt(a/joint.size), grip_rmse=np.sqrt(b/grip.size))


def resampling(ids):
    """Seed and whole trajectory draws crossed as in report_fr3_subtasks.paired."""
    names, episode = np.unique(ids[:, 0], return_inverse=True)
    rng = np.random.default_rng(20261217)
    e = rng.integers(len(names), size=(2000, len(names)))
    s = rng.integers(3, size=(2000, 3))
    return episode, e, s


def resample(means, design):
    """Pool all windows of selected episodes. Averaging across draws precedes sqrt."""
    episode, e, s = design
    require(means.shape == (3, len(episode)) and np.isfinite(means).all(), "Bad resampling grid")
    grouped = np.stack([np.bincount(episode, weights=row) for row in means])
    return (grouped[s[:, :, None], e[:, None, :]].sum(axis=2).mean(axis=1)
            / np.bincount(episode)[e].sum(axis=1))


def bounds(values):
    return np.quantile(values, [.025, .975])


def paired(a, b, design):
    """Signed RMSE and MSE of a minus b. Positive gain means a has lower error."""
    boot_a, boot_b = resample(a, design), resample(b, design)
    require(b.mean() > 0 and (boot_b > 0).all(), "Invalid contrast reference")
    dif, dif_b = np.sqrt(a.mean()) - np.sqrt(b.mean()), np.sqrt(boot_a) - np.sqrt(boot_b)
    gain, gain_b = 100*(1-np.sqrt(a.mean()/b.mean())), 100*(1-np.sqrt(boot_a/boot_b))
    return dict(rmse_diff=dif, rmse_lo=bounds(dif_b)[0], rmse_hi=bounds(dif_b)[1],
                mse_diff=(a-b).mean(), mse_lo=bounds(boot_a-boot_b)[0], mse_hi=bounds(boot_a-boot_b)[1],
                gain_pct=gain, gain_lo=bounds(gain_b)[0], gain_hi=bounds(gain_b)[1])


def rows_for(task, ref, folder, mode, seed, expected_view, expected_device, new):
    m, ledger = audit_training(folder, task, mode, seed, ref.train_count, len(ref.ids), new=new, stats=ref.stats)
    cfg = m["config"]
    if not new:
        ref_folder = folder.parent if expected_view == "" else folder.parent.parent
        require(m["split_sha256"] == ref.split_hash and m["index_sha256"] == INDEX and
                m["validation_sha256"] == sha(ref_folder / "validation.npz") and
                m["config_sha256"] == digest(cfg) and cfg.get("video_features", "") == expected_view and cfg["seed"] == seed and cfg["draws"] == 4 and
                cfg["target"] == "absolute command +1 to +16", f"Changed FR3 protocol at {folder}")
    require(expected_device in m["device"], f"Device mismatch {folder}")
    draws = 1 if mode == "act" else 4
    with np.load(folder / "val.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], ref.ids)
        if new:
            np.testing.assert_array_equal(z["target"], ref.target)
        err = raw_errors(z["native"], ref.target, draws)
        if new:
            np.testing.assert_array_equal(z["squared_error"], err)
    report = record(folder / "eval_val.json")["native"]
    np.testing.assert_allclose(np.sqrt(err.mean((0, 1))), report["per_dim"], rtol=1e-9, atol=1e-11)
    by_episode = []
    for episode in np.unique(ref.ids[:, 0]):
        mask = ref.ids[:, 0] == episode
        by_episode.append(dict(seed=seed, episode=f"ep{episode:03d}", windows=int(mask.sum()),
                               draws=draws, **sse_counts(err[:, mask])))
    per_window = np.stack([err[..., :7].mean((0, 2, 3))*1e6, err[..., 7].mean((0, 2))])
    aggregate = dict(seed=seed, windows=len(ref.ids), draws=draws, **sse_counts(err))
    return per_window, by_episode, aggregate, ledger


def fr3(runs, data, batch=None):
    root = runs / "fr3_subtasks_20261217"
    refs = references(root, data, with_train=batch is not None)
    episodes, seeds, training, scores, contrasts = [], [], [], [], []
    for task, ref in refs.items():
        design = resampling(ref.ids)
        models = {}
        jobs = [(root / "models" / source / task / view, source, view, mode, name, dev)
                for source, view, mode, name, dev in HISTORY]
        if batch:
            jobs += [(batch / "fr3/models" / task, "vt", "", k, v, "H200") for k, v in POLICIES.items()]
        for path, source, view, mode, name, device in jobs:
            variant = "Avg" if view == "time_mean" else "Full" if source != "vt" else "Native"
            meta = dict(task=task, device_panel=device, method=name, slots=variant, cohort=source)
            series = []
            for seed in SEEDS:
                folder = path / f"{mode}_s{seed}"
                errors, by_ep, by_seed, ledger = rows_for(task, ref, folder, mode, seed, view,
                                                          device, source == "vt")
                series.append(errors)
                episodes.extend({**meta, **v} for v in by_ep)
                seeds.append({**meta, **by_seed})
                training.append({**meta, **ledger, "path": str(folder.relative_to(runs))})
            x = np.stack(series, axis=1)
            models[device, name, variant] = x
            row = dict(**meta, windows=len(ref.ids), episodes=len(np.unique(ref.ids[:, 0])))
            for k, unit in enumerate(("joint_mrad", "grip_rmse")):
                row[unit] = np.sqrt(x[k].mean())
                row[unit+"_lo"], row[unit+"_hi"] = bounds(np.sqrt(resample(x[k], design)))
            scores.append(row)
        pairs = []
        for device in ("RTX 5090", "H20"):
            primary = device, "CASR", "Full"
            pairs.extend((primary, (device, name, "Full")) for name in ("Vision", "Parallel"))
            if batch:
                pairs.extend((primary, ("H200", name, "Native")) for name in POLICIES.values())
        pairs.extend((("H20", name, "Full"), ("H20", name, "Avg")) for name in ("CASR", "Parallel"))
        for x, y in pairs:
            for k, unit in enumerate(("joint_mrad", "grip_fraction")):
                contrasts.append(dict(task=task, measure=unit, panel_a=x[0], method_a=x[1], slots_a=x[2],
                                      panel_b=y[0], method_b=y[1], slots_b=y[2], matched_device=int(x[0] == y[0]),
                                      **paired(models[x][k], models[y][k], design)))
    match_orders(training)
    return dict(fr3_trajectory=episodes, fr3_seed=seeds, fr3_training=training,
                fr3_summary=scores, fr3_contrasts=contrasts)
