"""Decompose raw-action errors and compare paired, aligned sampling outputs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import (CHANNELS, EpisodeBootstrap, error_report, percentile, save_json,
                                        window_errors, window_metadata)


def error_components(samples, target, boot):
    """Orthogonal two-way split of raw MSE, over seeds and over time within a chunk.

    Average energies AFTER squaring each window/channel. A signed global mean
    could otherwise hide offsets that cancel across trajectories or joints.
    """
    e = np.asarray(samples, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    if (e.ndim != 4 or e.shape[1:] != (len(boot.inv), 16, 8)
            or np.shape(target) != e.shape[1:] or not len(e) or not np.isfinite(e).all()):
        raise ValueError("Expected finite aligned errors [seeds, windows, 16, 8]")
    mean = e.mean(0, keepdims=True)
    noise = e - mean
    offset = e.mean(2, keepdims=True)
    mean_offset = mean.mean(2, keepdims=True)
    noise_offset = noise.mean(2, keepdims=True)
    within = e - offset
    # Project the centered residual onto the linear time axis. The orthogonal
    # remainder can include curvature, timing errors and jitter.
    t = np.arange(e.shape[2], dtype=np.float64) - (e.shape[2] - 1) / 2
    t = t[None, None, :, None]
    trend = t * (within * t).sum(2, keepdims=True) / np.square(t).sum()
    components = {
        "total": e, "offset": offset, "within": within, "linear_trend": trend,
        "nonlinear": within - trend, "mean_prediction": mean, "sampling": noise,
        "mean_offset": mean_offset, "mean_within": mean - mean_offset,
        "sampling_offset": noise_offset, "sampling_within": noise - noise_offset,
    }
    output = {}
    for group, channels in CHANNELS.items():
        energy = {name: np.square(x[..., channels]).mean(axis=(0, 2, 3))
                  for name, x in components.items()}
        for total, a, b in (("total", "offset", "within"), ("within", "linear_trend", "nonlinear"),
                            ("total", "mean_prediction", "sampling"),
                            ("offset", "mean_offset", "sampling_offset"),
                            ("within", "mean_within", "sampling_within")):
            np.testing.assert_allclose(energy[total], energy[a] + energy[b], atol=1e-14, rtol=1e-11)
        scores = {name + "_mse": float(values.mean()) for name, values in energy.items()}
        scores["sampling_var_ddof1"] = (scores["sampling_mse"] * len(e) / (len(e) - 1)
                                       if len(e) > 1 else None)
        denom = scores["total_mse"]
        for name in ("offset", "within", "sampling", "sampling_offset", "sampling_within",
                     "mean_offset", "mean_within", "linear_trend", "nonlinear"):
            scores[name + "_fraction"] = scores[name + "_mse"] / denom if denom else None
        totals = boot.means(energy["total"])
        for name in ("offset", "sampling"):
            scores[name + "_fraction_ci95"] = (percentile(boot.means(energy[name]) / totals)
                                                if (totals > 0).all() else None)
        output[group] = scores
    return output


def sampling_report(samples, target, boot, **references):
    """Separate single-draw risk, squared error of the draw mean, and variance."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 4:
        raise ValueError("Need an explicit seed dimension")
    draw_errors = window_errors(samples, target)
    ensemble_errors = window_errors(samples.mean(0), target)
    variances = window_errors(samples, samples.mean(0))
    for h, groups in draw_errors.items():
        for g, risk in groups.items():
            np.testing.assert_allclose(risk, ensemble_errors[h][g] + variances[h][g],
                                       atol=1e-14, rtol=1e-11)
    return {
        "first_draw": error_report(window_errors(samples[0], target), boot, **references),
        "mean_draw": error_report(draw_errors, boot, **references),
        "ensemble": error_report(ensemble_errors, boot, **references),
        "variance": {h: {g: float(v.mean()) for g, v in row.items()} for h, row in variances.items()},
        "components": error_components(samples, target, boot),
    }


ARM_SETTINGS = {"A": ("vision", "fixed"), "B": ("vision", "refresh"),
                "C": ("query", "fixed"), "D": ("query", "refresh")}
COMPARISONS = (
    ("A.fixed", "A.refresh"), ("C.fixed", "C.refresh"),
    ("B.refresh", "B.fixed"), ("D.refresh", "D.fixed"),
    ("A.fixed", "B.refresh"), ("C.fixed", "D.refresh"),
    ("A.fixed", "B.fixed"), ("C.fixed", "D.fixed"),
    ("A.refresh", "B.refresh"), ("C.refresh", "D.refresh"),
    ("A.fixed", "C.fixed"), ("B.refresh", "D.refresh"),
)


def check_aligned(reference, actual, fields=("episode", "t", "true", "anchor")):
    for name in fields:
        if not np.array_equal(reference[name], actual[name]):
            raise ValueError(f"Cannot pair samples: {name} differs")


def load_draws(folder, mode):
    """Verify identifiers and recompute each original prediction hash from saved bytes."""
    import hashlib

    meta = json.loads((folder / (mode + ".json")).read_text())
    with np.load(folder / (mode + ".npz"), allow_pickle=False) as f:
        fields = dict(f)
    keys = [(str(e), int(t)) for e, t in zip(fields["episode"], fields["t"])]
    if keys != sorted(keys) or meta["read_mode"] != mode:
        raise ValueError(f"Unexpected order or read mode at {folder}/{mode}")
    for key, value in window_metadata(keys, fields["true"], fields["anchor"]).items():
        if meta[key] != value:
            raise ValueError(f"{key} does not match NPZ at {folder}/{mode}")
    seeds = fields["sampler_seeds"].tolist()
    if not seeds or seeds != meta["sampler_seeds"] or len(set(seeds)) != len(seeds):
        raise ValueError("Sampler seeds are missing, repeated or changed")
    pred = fields["pred"]
    if pred.shape != (len(seeds), len(keys), 16, 8) or not np.isfinite(pred).all():
        raise ValueError("Inconsistent draw count, shape or values")
    hashes = []
    for draw in pred:
        digest = hashlib.sha256()
        for key, p in zip(keys, draw):
            digest.update(json.dumps((key, list(p.shape), "torch." + str(p.dtype))).encode("utf-8"))
            digest.update(p.tobytes())
        hashes.append(digest.hexdigest())
    if hashes != meta["prediction_sha256"]:
        raise ValueError("Prediction hash mismatch")
    return meta, fields


def validate_screen(meta, arm, manifest, baseline):
    fusion, native = ARM_SETTINGS[arm]
    expected = {"split": "val", "fusion": fusion, "train_read_mode": native,
                "n_loops": 4, "nfe": 10, "step": 1500, "seed": 0, "train_seed": 0,
                "sampler_seeds": list(range(8)), "config_hash": manifest["config_hash"],
                "split_sha256": manifest["splits"]["val"]["sha256"],
                "windows": 128, "episodes": 22, "windows_sha256": baseline["windows_sha256"]}
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError(f"Wrong {key} for {arm}: {meta[key]} (expected {value})")
    if any(v["sha256"] != baseline["split_sha256"][k] for k, v in manifest["splits"].items()):
        raise ValueError("Different split across baseline and checkpoint")


def check_old_scores(scores, meta, ref):
    """Cross-check native draw hashes or swapped group RMSE against the independent script."""
    if any(ref[k] != meta[k] for k in ("fusion", "read_mode", "split", "windows")):
        raise ValueError("Reference settings differ from sampling run")
    if meta["read_mode"] == meta["train_read_mode"]:
        if (ref["prediction_sha256"] != meta["prediction_sha256"][0]
                or ref["config_hash"] != meta["config_hash"] or ref["seed"] != meta["seed"]):
            raise ValueError("Native reference failed")
        return {"native_predictions_bitwise": True}
    differences = []
    for h in ("1", "8", "16"):
        for g in ("joints", "gripper"):
            current = scores["first_draw"][h][g]["rmse"]
            original = ref["horizons"][h][g]["rmse"]
            differences.append(abs(current - original))
            np.testing.assert_allclose(current, original, rtol=1e-6, atol=1e-9)
    return {"swap_max_abs_rmse_difference": max(differences)}


def compare(reference, candidate, boot):
    """Positive gains favor the candidate. Draws never act as independent episodes."""
    return {h: {g: boot.paired(values, candidate[h][g]) for g, values in groups.items()}
            for h, groups in reference.items()}


def risk_views(samples, target):
    return {key: window_errors(pred, target)
            for key, pred in (("first_draw", samples[0]), ("mean_draw", samples),
                              ("ensemble", samples.astype(np.float64).mean(0)))}


def draw_rmse(samples, target):
    by_seed = [window_errors(p, target) for p in samples]
    return {h: {g: [float(np.sqrt(s[h][g].mean())) for s in by_seed] for g in CHANNELS}
            for h in by_seed[0]}


def screen(root, runs):
    meta = json.loads((root / "baseline.json").read_text())
    with np.load(root / "baseline.npz", allow_pickle=False) as f:
        base = dict(f)
    keys = list(zip(base["episode"], base["t"]))
    target, anchor = base["true"], base["anchor"]
    for key, value in window_metadata(keys, target, anchor).items():
        if meta[key] != value:
            raise ValueError(f"Baseline {key} does not match NPZ")
    if not np.array_equal(base["hold"], np.broadcast_to(anchor[:, None], target.shape)):
        raise ValueError("Hold does not repeat the current action")
    boot = EpisodeBootstrap(base["episode"], meta["bootstrap"]["draws"], meta["bootstrap"]["seed"])
    refs = {k: window_errors(base[k], target)
            for k in ("hold", "hold_state", "ridge_state_matched", "ridge_state_full")}
    for method, errors in refs.items():
        for h, row in errors.items():
            for g, mse in row.items():
                np.testing.assert_allclose(mse.mean(), meta["methods"][method][h][g]["mse"],
                                           rtol=1e-11, atol=1e-15)
    scores, risks = {}, {}
    for arm, (_, native) in ARM_SETTINGS.items():
        folder = runs / ("mech_" + arm)
        manifest = json.loads((folder / "manifest.json").read_text())
        fingerprint = None
        for mode in ("fixed", "refresh"):
            name = arm + "." + mode
            info, data = load_draws(root / arm, mode)
            validate_screen(info, arm, manifest, meta)
            check_aligned(base, data)
            if fingerprint is not None and fingerprint != info["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed between read modes for {arm}")
            fingerprint = info["checkpoint_sha256"]
            samples = data["pred"]
            risks[name] = risk_views(samples, target)
            report = sampling_report(samples, target, boot, **refs)
            ref_file = "eval_val.json" if mode == native else "eval_" + mode + ".json"
            ref = json.loads((folder / ref_file).read_text())
            report["verification"] = check_old_scores(report, info, ref)
            report["first_components"] = error_components(samples[:1], target, boot)
            report["draw_rmse"] = draw_rmse(samples, target)
            report["metadata"] = info
            scores[name] = report
            print(f"{name} joint RMSE: "
                  + " ".join(f"{report['mean_draw'][h]['joints']['rmse']:.6f}" for h in ("1", "8", "16"))
                  + f" | {report['verification']}", file=sys.stderr)
    contrasts = {a + " minus " + b: {view: compare(risks[a][view], risks[b][view], boot)
                                    for view in risks[a]} for a, b in COMPARISONS}
    return {**window_metadata(keys, target, anchor), "bootstrap": boot.metadata,
            "sampler_seeds": list(range(8)), "train_seed": 0, "methods": scores, "contrasts": contrasts,
            "baseline_components": {k: error_components(base[k][None], target, boot) for k in refs}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="baseline plus A/B/C/D sample directories")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="original manifests and evaluations")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.json.exists():
        parser.error("Output exists, choose a new path")
    save_json(args.json, screen(args.root, args.runs))


if __name__ == "__main__":
    main()
