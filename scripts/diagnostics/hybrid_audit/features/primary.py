"""Recheck the three primary panels directly from original NPZ columns on CPU.

Run after analyze.py --root AUDIT --label primary --out REVIEW

    python primary.py --root AUDIT --review REVIEW --out NEW_DIRECTORY

Equal-weight training seeds, five fixed flow times and validation windows.
Endpoint and phase summaries are descriptive. No intervals or resampling.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PHASES = {"draw": ("approach", "transfer"), "dispense": ("withdraw", "over_to_release"),
          "recog07": ("before", "contact")}
MODES = ("vision", "parallel", "query", "hybrid")
GRID = (0., .25, .50, .75, 1.)
KEYS = (
    "fm_mse", "fm_joint_mse", "fm_grip_mse", "h_rms", "hn_rms", "t_rms", "t_over_hn",
    "cos_t_hn", "q_pre_over_hn", "q_over_q_pre", "cos_q_q_pre", "cos_q_hn", "q_vid_rms",
    "gate", "gate_t_rms", "rv_rms", "gate_t_over_rv", "cos_gate_t_rv", "gate_t_share_y",
    "rv_share_y", "y_rms", "yn_over_y", "ff_over_y", "evidence_over_h", "t_slot_rel",
    "rv_slot_rel", "evidence_slot_rel", "vid_eff_tokens", "vid_top1", "vid_time0_mass",
    "vid_space_cond_eff", "vid_slot_tv", "vid_time_slot_tv", "vid_cam_space_slot_tv",
    "vid_space_tv_across_time", "tac_eff_tokens", "tac_time_center",
)
CURVES = ("fm_mse_h", "t_over_hn_h", "gate_t_over_rv_h", "gate_t_share_y_h",
          "evidence_over_h_h", "vid_eff_tokens_h", "vid_slot_tv_h", "vid_time0_mass_h")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if isinstance(v, float) and np.isnan(v) else v for k, v in row.items()})


def _inputs(root, review, task, mode, valid, checks):
    folder = root / "B_features" / "primary" / task
    records = _read(root / "shared" / task / "models.json")["models"]
    raw, curves = [], []
    for seed in range(3):
        key = f"{mode}_s{seed}"
        receipt = _read(folder / (key + ".json"))
        record = records[key]
        config = record["manifest"]["config"]
        path = folder / (key + ".npz")
        expected = (mode, seed, "block1", 8000, "recog/07" if task == "recog07" else task)
        if (tuple(config[k] for k in ("mode", "seed", "site", "steps", "task")) != expected
                or receipt["weights"] != record["completed"]["sha256"]["policy.pt"]
                or not checks[task, mode, seed] == receipt["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError(f"inconsistent primary model or output {path}")
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["rows"], np.arange(len(valid)))
            np.testing.assert_array_equal(z["tau"], GRID)
            raw.append(np.stack([z[k][:, valid] for k in KEYS], axis=-1))
            curves.append(np.stack([z[k][:, valid].mean((0, 1), dtype="d") for k in CURVES]))
        with np.load(review / f"{task}_s{seed}.npz", allow_pickle=False) as summary:
            for suffix in ("", "_h"):
                counts = summary["valid_windows" + suffix]
                # Primary columns are either fully supported or inactive within
                # a group. Check each group against its fully supported MSE.
                base = "fm_mse" + suffix
                names = summary["curves" if suffix else "scalars"].tolist()
                j = names.index(base)
                n = counts[:, j:j+1]
                if ((counts != 0) & (counts != n)).any():
                    raise ValueError("partial support in a primary metric")
    return np.stack(raw), np.stack(curves)


def summarize(root, review, out):
    with (review / "overview.csv").open(encoding="utf-8") as stream:
        reference = {(r["task"], r["mode"], int(r["seed"]), r["phase"], r["tau"]): r
                     for r in csv.DictReader(stream) if r["split"] == "val" and r["subset"] == "all"
                     and r["average"] == "window_mean" and not r["minus"]}
    checks = {(j["task"], j["mode"], j["seed"]): j["sha256"] for j in _read(review / "checks.json")["jobs"]}
    overview, paired, per_h, contrasts = [], [], [], []
    for task, (first, second) in PHASES.items():
        with (root / "shared" / task / "windows.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        valid = np.array([r["split"] == "val" for r in rows])
        phase = np.array([r["phase"] for r in rows])[valid]
        episodes = np.array([r["episode"] for r in rows])[valid]
        fm = {}
        for mode in MODES:
            data, curves = _inputs(root, review, task, mode, valid, checks)
            fm[mode] = data[..., KEYS.index("fm_mse")].astype("d")
            for stage in ("ALL", *np.unique(phase)):
                keep = (phase == stage) if stage != "ALL" else np.ones(len(phase), dtype=bool)
                selected = data[:, :, keep, :]
                for time, vals in [("ALL", selected), *((str(t), selected[:, i:i+1])
                                                        for i, t in enumerate(GRID))]:
                    seed_means = vals.mean((1, 2), dtype="d")
                    for seed in range(3):
                        ref = reference[task, mode, seed, stage, time]
                        np.testing.assert_allclose(seed_means[seed], [float(ref[k] or "nan") for k in KEYS],
                                                   atol=1e-10, rtol=1e-10, equal_nan=True)
                    overview.append(dict(task=task, mode=mode, phase=stage, tau=time,
                                         windows=int(keep.sum()), episodes=len(np.unique(episodes[keep])),
                                         **dict(zip(KEYS, seed_means.mean(0)))))
            if mode == "hybrid":
                for h in range(16):
                    per_h.append(dict(task=task, position=h+1, **dict(zip(CURVES, curves[:, :, h].mean(0)))))
                for ep in np.unique(episodes):
                    masks = [(episodes == ep) & (phase == p) for p in (first, second)]
                    if not all(np.any(m) for m in masks):
                        continue
                    both = [data[:, :, m, :].mean((0, 1, 2), dtype="d") for m in masks]
                    paired.append(dict(task=task, episode=ep, first=first, second=second,
                                       **dict(zip(KEYS, both[1] - both[0]))))
        difference = fm["hybrid"] - fm["parallel"]
        for seed in (0, 1, 2, "ALL"):
            s = slice(None) if seed == "ALL" else slice(seed, seed+1)
            hybrid = fm["hybrid"][s]
            delta = difference[s]
            contrasts.append(dict(task=task, seed=seed, hybrid=hybrid.mean(),
                                  parallel=fm["parallel"][s].mean(), delta=delta.mean(),
                                  delta_first_four=delta[:, :4].mean(),
                                  delta_endpoint=delta[:, 4].mean(),
                                  hybrid_endpoint_fraction=hybrid[:, 4].sum()/hybrid.sum()))
    out.mkdir(parents=True, exist_ok=False)
    _save(out / "validation.csv", overview)
    _save(out / "hybrid_horizons.csv", per_h)
    _save(out / "hybrid_phase_pairs.csv", paired)
    _save(out / "fm_hybrid_minus_parallel.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "review", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root, args.review, args.out)
