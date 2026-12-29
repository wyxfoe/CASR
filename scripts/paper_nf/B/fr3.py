"""FR3 expert command prediction. Pool squared error, never average RMSEs."""

import json
from itertools import product
from math import isfinite, sqrt

import numpy as np

from .common import ADAPTIVE, BOOT_SEED, REPS, SEEDS, TASKS, VT, by, check, equal, index, read

LABEL = "absolute_command_t+1_to_t+16"
F1_MODES = ("V", "D", "Full", "IS")
METRICS = ("joint_rmse_mrad", "gripper_rmse")
VT_KEY = ("task", "device_panel", "method", "slots", "cohort")


def rmse(sse, count, scale=1):
    check(count > 0 and isfinite(sse) and sse >= 0, "invalid squared error or count")
    return scale * sqrt(sse / count)


def errors(cells, draws):
    """Collect one grid of trajectory totals, ordered seed, episode, then SSE/count."""
    lookup = index(cells, "seed", "episode")
    episodes = sorted({r["episode"] for r in cells}, key=lambda x: int(x.removeprefix("ep")))
    check(lookup.keys() == set(product(SEEDS, episodes)), "incomplete trajectory grid")
    values = []
    for seed, episode in product(SEEDS, episodes):
        r = lookup[seed, episode]
        n = int(r["windows"])
        check(n > 0 and n == int(lookup["0", episode]["windows"]) and int(r["draws"]) == draws,
              "inconsistent FR3 trajectory")
        jn, gn = int(r["joint_n"]), int(r["gripper_n"])
        check(jn == 7*gn and gn == 16*n*draws, "incorrect FR3 element count")
        js, gs = float(r["joint_sse_rad2"]), float(r["gripper_sse"])
        equal(rmse(js, jn, 1000), r["joint_rmse_mrad"], "trajectory joint RMSE")
        equal(rmse(gs, gn), r["gripper_rmse"], "trajectory gripper RMSE")
        values.append([js, jn, gs, gn])
    return np.array(values).reshape(3, len(episodes), 4)


def pooled(totals):
    return np.sqrt(totals[..., ::2] / totals[..., 1::2]) * [1000, 1]


def resample(grid, repetitions, seed):
    rng = np.random.default_rng(seed)
    n = grid.shape[1]
    ids = rng.integers(n, size=(repetitions, n))
    seeds = rng.integers(3, size=(repetitions, 3))
    fixed = grid.sum(axis=0)[ids].sum(axis=1)
    crossed = grid[seeds[:, :, None], ids[:, None, :]].sum(axis=(1, 2))
    return pooled(fixed), pooled(crossed)


def metadata(task, split):
    return dict(task="FR3", subtask=task, split="val", label=LABEL, horizon=16,
                train_demos=int(split["train_demos"]), episodes=int(split["val_demos"]),
                windows=int(split["val_windows"]), joint_unit="mrad", gripper_unit="fraction")


def summarize_grid(label, grid, draws, weights, repetitions=REPS, boot_seed=BOOT_SEED):
    fixed, crossed = resample(grid, repetitions, boot_seed)
    bounds = np.percentile(crossed, [2.5, 97.5], axis=0)
    check(grid.shape[1] == label["episodes"] and len(set(weights)) == 3, "FR3 cohort identity")
    summary = []
    for seed in ("all", *SEEDS):
        total = grid.sum(axis=(0, 1)) if seed == "all" else grid[int(seed)].sum(axis=0)
        nseeds = 3 if seed == "all" else 1
        windows = label["windows"] * nseeds
        check(total[3] == windows * 16 * draws, "FR3 denominator differs from split")
        row = dict(label, seed=seed, seeds=nseeds, seed_windows=windows, draws=draws,
                   aggregation="micro_sse", joint_rmse_mrad=pooled(total)[0], gripper_rmse=pooled(total)[1],
                   joint_sse_rad2=total[0], joint_n=int(total[1]), gripper_sse=total[2], gripper_n=int(total[3]),
                   weight_id="|".join(weights) if seed == "all" else weights[int(seed)], status="verified")
        if seed == "all":
            row.update(joint_low=bounds[0, 0], joint_high=bounds[1, 0],
                       grip_low=bounds[0, 1], grip_high=bounds[1, 1], repetitions=repetitions,
                       bootstrap_seed=boot_seed, resampling="trajectory_x_seed")
        summary.append(row)
    return summary, (pooled(grid.sum(axis=(0, 1))), fixed, crossed)


def axes(cells, task, mode, records):
    result = []
    for record in records:
        seed = record["seed"]
        group = [r for r in cells if seed == "all" or r["seed"] == seed]
        count = record["joint_n"] // 7
        per_axis = {f"j{i}_rmse_mrad": sqrt(sum(float(r[f"j{i}_rmse_mrad"])**2 * int(r["gripper_n"])
                                             for r in group)/count) for i in range(1, 8)}
        equal(sqrt(sum(v*v for v in per_axis.values()) / 7), record["joint_rmse_mrad"], "seven-axis RMSE")
        result.append(dict(subtask=task, mode=mode, seed=seed, per_axis_n=count, **per_axis))
    return result


def f1(results, models, splits):
    data = results / ADAPTIVE / "data"
    groups = by(read(data / "fr3_demo.csv"), "task", "mode")
    reference = index(read(data / "fr3_summary.csv"), "task", "mode", "seed")
    summaries, effects, joints = [], [], []
    for task in TASKS:
        distributions = {}
        for mode in F1_MODES:
            cells = groups[task, mode]
            grid = errors(cells, 4)
            weights = [models[task, mode, seed]["checkpoint_sha256"] for seed in SEEDS]
            label = dict(metadata(task, splits[task,]), cohort="F1", model_version="adaptive_v1",
                         hardware="H200", mode=mode, slots="current_and_strict_past",
                         source=f"{ADAPTIVE}/data/fr3_demo.csv")
            records, distributions[mode] = summarize_grid(label, grid, 4, weights)
            for r in records:
                ref = reference[task, mode, r["seed"]]
                for k in (*METRICS, "joint_sse_rad2", "joint_n", "gripper_sse", "gripper_n", "seed_windows"):
                    equal(r[k], ref[k], f"F1 {task} {mode} {k}")
            summaries.extend(records)
            joints.extend(axes(cells, task, mode, records))
        for contrast in ("Full-V", "Full-D", "Full-IS", "D-V", "IS-D", "IS-V"):
            left, right = contrast.split("-")
            delta, fixed, crossed = [a-b for a, b in zip(distributions[left], distributions[right])]
            for strategy, dist in (("trajectory", fixed), ("trajectory_x_seed", crossed)):
                low, high = np.percentile(dist, [2.5, 97.5], axis=0)
                for i, metric in enumerate(METRICS):
                    effects.append(dict(task=task, contrast=contrast, metric=metric, resampling=strategy,
                                        delta=delta[i], ci95_low=low[i], ci95_high=high[i],
                                        repetitions=REPS, bootstrap_seed=BOOT_SEED,
                                        analysis="original" if left == "Full" else "development"))
    lookup = index(effects, "task", "contrast", "metric", "resampling")
    for file, strategy in (("fr3_crossed_intervals.csv", "trajectory_x_seed"), ("fr3_paired.csv", "trajectory")):
        for r in read(data / file):
            row = lookup[r["task"], r["contrast"], r["metric"], strategy]
            for k in ("delta", "ci95_low", "ci95_high"):
                equal(r[k], row[k], f"F1 {strategy} {k}")
    return summaries, effects, joints


def historical(results, splits, include_vt=False):
    """Keep the original slots and hardware panels. CASR in this packet means old Query."""
    base = results / VT
    training = index(read(base / "fr3_training.csv"), *VT_KEY, "seed")
    per_seed = index(read(base / "fr3_seed.csv"), *VT_KEY, "seed")
    summary = index(read(base / "fr3_summary.csv"), *VT_KEY)
    time = json.loads((results / "tacmind_pilot/fr3_time.json").read_bytes())["tasks"]
    records = []
    for key, cells in by(read(base / "fr3_trajectory.csv"), *VT_KEY).items():
        task, hardware, method, slots, cohort = key
        if cohort == "vt" and not include_vt:
            continue
        for r in cells:
            r.update(gripper_sse=r["grip_sse"], gripper_n=r["grip_n"],
                     joint_rmse_mrad=r["joint_mrad"], gripper_rmse=r["grip_rmse"])
        draws = 1 if method == "ACT-Tactile" else 4
        grid = errors(cells, draws)
        models = [training[key + (seed,)] for seed in SEEDS]
        weights = [m["weights_sha256"] for m in models]
        mode = "Query" if method == "CASR" else method
        label = dict(metadata(task, splits[task,]), model_version="native_vt" if cohort == "vt" else "legacy_32D",
                     hardware=hardware, cohort=cohort, mode=mode, slots=slots,
                     source=f"{VT}/fr3_trajectory.csv")
        group, _ = summarize_grid(label, grid, draws, weights, 2000, 20261217)
        for row in group:
            seed = row["seed"]
            ref = summary[key] if seed == "all" else per_seed[key + (seed,)]
            for k, old in zip(METRICS, ("joint_mrad", "grip_rmse")):
                equal(row[k], ref[old], f"{cohort} {seed} {old}")
            if seed == "all":
                for k, old in (("joint_low", "joint_mrad_lo"), ("joint_high", "joint_mrad_hi"),
                               ("grip_low", "grip_rmse_lo"), ("grip_high", "grip_rmse_hi")):
                    equal(row[k], ref[old], f"historical {cohort} {k}")
            if cohort == "time01":
                model = mode.lower() + ("/full" if slots == "Full" else "/time_mean")
                for k, old in zip(METRICS, ("joint_mrad", "gripper")):
                    original = time[task][old]["models"][model]
                    value = original["rmse"] if seed == "all" else original["seeds"][int(seed)]
                    equal(row[k], value, f"time01 {model} {k}")
        records.extend(group)
    return records


def legacy_controls(results, splits, history):
    """Summary-only historical controls. No inference of SSE or uncertainty from rounded results."""
    existing = {r["weight_id"]: r for r in history if r["seed"] != "all"}
    controls = []
    for cohort, file, hardware in (("dit02", "fr3", "RTX 5090"), ("loops01", "fr3_loop", "H20")):
        source = f"casr_studies/data/{file}.json"
        data = json.loads((results / source).read_bytes())
        check(data["seeds"] == [0, 1, 2] and data["draws"] == 4, "legacy protocol")
        for task, group in data["tasks"].items():
            check(hardware in group["device"], "legacy hardware")
            for mode, weights in group["checkpoints"].items():
                stats = group["stats"][mode]
                aggregate = (1000*stats["joint"]["chunk"], stats["gripper"]["chunk"])
                if any(w in existing for w in weights):
                    for w, pair in zip(weights, stats["seed_rmse"]):
                        for k, value in zip(METRICS, pair):
                            equal(existing[w][k], value, f"duplicate historical reference {mode} {k}")
                    continue
                label = dict(metadata(task, splits[task,]), model_version="legacy_32D", cohort=cohort,
                             hardware=hardware, mode=mode, slots="Full", source=source,
                             aggregation="reported_micro", draws=4, status="published_summary")
                for seed, pair in zip(("all", *SEEDS), [aggregate, *stats["seed_rmse"]]):
                    count = 3 if seed == "all" else 1
                    controls.append(dict(label, seed=seed, seeds=count, seed_windows=count*group["windows"],
                                         weight_id="|".join(weights) if seed == "all" else weights[int(seed)],
                                         joint_rmse_mrad=pair[0], gripper_rmse=pair[1]))
    return controls
