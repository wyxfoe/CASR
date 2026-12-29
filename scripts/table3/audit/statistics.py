"""Paired development effects in percentage points. The independent unit is the scene."""
from itertools import product

import numpy as np

from .common import METRICS, NAMES, SCENES, SEEDS, TASK, digest, require

CONTRASTS = {
    "V-V_CUR": ("V", "V_CUR"),
    "NF-NF_CUR": ("NF", "NF_CUR"),
    "(NF-NF_CUR)-(V-V_CUR)": ("NF", "NF_CUR", "V", "V_CUR"),
    "NF-NF_SHARED": ("NF", "NF_SHARED"),
    "NF-NF_POST": ("NF", "NF_POST"),
}
POSE = tuple(f"{phase}_{part}_sha256" for phase in ("reset", "initial")
             for part in ("joints", "objects", "destination"))
BOOT_SEED = 20261230
DRAWS = 10000


def totals(episodes, mode, seed=None):
    seeds = SEEDS if seed is None else (seed,)
    selected = [episodes[mode, s, i] for s, i in product(seeds, SCENES) if (mode, s, i) in episodes]
    planned = len(seeds) * len(SCENES)
    record = dict(task=TASK, mode=mode, variant=NAMES[mode])
    if seed is not None:
        record["seed"] = seed
    record.update(planned=planned, terminals=len(selected), missing=planned-len(selected))
    for metric in METRICS:
        observed = [r[metric] for r in selected if r[metric] is not None]
        n = len(observed)
        require(all(type(v) is int and v in (0, 1) for v in observed), f"invalid {metric}")
        record[metric + "_num"] = sum(observed) if n else None
        record[metric + "_den"] = n
        record[metric + "_unknown"] = planned - n
        record[metric + "_pct"] = f"{100 * sum(observed) / planned:.1f}" if n == planned else None
    return record


def mismatch(entries):
    """All arms must agree at both times for the strict sensitivity analysis."""
    if any(r is None for r in entries):
        return "missing_terminal"
    if any(not r.get(k) for k in POSE for r in entries):
        return "unknown_pose"
    return "|".join(k.removesuffix("_sha256") for k in POSE if len({r[k] for r in entries}) > 1)


def differences(episodes, arms, metric):
    delta = np.full((len(SCENES), len(SEEDS)), np.nan)
    strict = np.zeros(delta.shape, dtype=bool)
    reasons = []
    for i, scene in enumerate(SCENES):
        for j, seed in enumerate(SEEDS):
            entries = [episodes.get((m, seed, scene)) for m in arms]
            reason = mismatch(entries)
            strict[i, j] = not reason
            if reason and reason != "missing_terminal":
                reasons.append((seed, scene, reason))
            if all(r is not None and r[metric] is not None for r in entries):
                a, b, *other = (r[metric] for r in entries)
                value = a - b
                if other:
                    value -= other[0] - other[1]
                delta[i, j] = value
    return delta, strict, reasons


def ratio(numerator, denominator):
    return round(100 * float(numerator) / denominator, 12) if denominator else None


def estimate(values, indices, direct):
    # A cluster draw repeats all available common seed keys for that scene.
    # A draw with no usable pair has no estimate. Never impute a failure.
    finite = np.isfinite(values)
    n = int(finite.sum())
    counts = finite.sum(axis=1)
    sums = np.nansum(values, axis=1)
    lo = hi = None
    usable = 0
    if n:
        den = counts[indices].sum(axis=1)
        num = sums[indices].sum(axis=1)
        valid = den > 0
        usable = int(valid.sum())
        if usable:
            percent = 100 * num[valid] / den[valid]
            lo, hi = (round(float(x), 12) for x in np.percentile(percent, [2.5, 97.5], method="linear"))
    wins, ties, losses = (None, None, None)
    if direct and n:
        wins, ties, losses = (int((values == x).sum()) for x in (1, 0, -1))
        require(wins + ties + losses == n and wins - losses == sums.sum(), "invalid direct contrast")
    return dict(pairs=n, clusters=int((counts > 0).sum()), wins=wins, ties=ties, losses=losses,
                delta_sum=int(sums.sum()) if n else None, delta_pp=ratio(sums.sum(), n),
                ci95_low_pp=lo, ci95_high_pp=hi, valid_draws=usable)


def paired(episodes):
    # This is the only bootstrap draw in a reconstruction. Reuse it for every
    # contrast, metric, subset and seed, including the four-arm interaction.
    indices = np.random.default_rng(BOOT_SEED).integers(0, len(SCENES), size=(DRAWS, len(SCENES)))
    fingerprint = digest(indices.astype("<i8").tobytes())
    output, differences_by_key = [], []
    for contrast, arms in CONTRASTS.items():
        for metric in METRICS:
            delta, strict, issues = differences(episodes, arms, metric)
            if metric == METRICS[0]:
                differences_by_key.extend((contrast, *v) for v in issues)
            for subset, seed in product(("all", "strict"), ("all", *SEEDS)):
                part = slice(None) if seed == "all" else slice(seed, seed + 1)
                common = delta[:, part]
                mask = strict[:, part]
                kept = np.where(mask, common, np.nan) if subset == "strict" else common
                summary = estimate(kept, indices, len(arms) == 2)
                k = summary["pairs"]
                status = "complete" if k == kept.size else "exploratory" if k else "unavailable"
                output.append(dict(task=TASK, contrast=contrast, metric=metric,
                                   subset=subset, seed=seed, status=status, planned=kept.size,
                                   common_pairs=int(np.isfinite(common).sum()),
                                   strict_pairs=int((mask & np.isfinite(common)).sum()),
                                   **summary, bootstrap_seed=BOOT_SEED, draws=DRAWS,
                                   indices_sha256=fingerprint))
    return output, differences_by_key
