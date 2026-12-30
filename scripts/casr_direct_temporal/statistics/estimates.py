"""Scene-cluster bootstrap with one shared, immutable draw matrix for all endpoints."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .records import SCENES, SEEDS, require


BOOTSTRAP_SEED = 20261229
REPETITIONS = 10_000
QUANTILES = (.025, .975)


@lru_cache(maxsize=1)
def sampling_plan():
    # Match the historical PCG64 int64 stream exactly. Never resample seeds separately.
    gen = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    n = len(SCENES)
    index = gen.integers(0, n, size=(REPETITIONS, n), dtype=np.int64)
    counts = np.zeros_like(index)
    np.add.at(counts, (np.arange(REPETITIONS)[:, None], index), 1)
    for array in (index, counts):
        array.setflags(write=False)
    return index, counts


def save_draws(path):
    index, counts = sampling_plan()
    with path.open("xb") as handle:
        np.savez_compressed(handle, indices=index, scene_ids=np.asarray(SCENES),
                            counts=counts, seeds=np.asarray(SEEDS),
                            bootstrap_seed=np.int64(BOOTSTRAP_SEED))


def interval(draws, clusters):
    """A missing denominator never counts as zero. No CI from a single cluster."""
    if clusters < 2:
        return None, None, 0
    keep = draws[np.isfinite(draws)]
    if not keep.size:
        return None, None, 0
    lo, hi = np.quantile(keep, QUANTILES, method="linear")
    return round(float(lo), 12) or 0.0, round(float(hi), 12) or 0.0, len(keep)


def estimate(values):
    """Scene-equal mean and paired CI. Values map (scene, training seed) to a scalar.

    For restricted sensitivity sets only represented scenes contribute to a draw,
    retaining the common draw matrix. All complete contrasts include all 20 scenes.
    """
    total = np.zeros(len(SCENES))
    count = np.zeros(len(SCENES))
    for (scene, seed), value in values.items():
        require(seed in SEEDS and np.isfinite(value), "Nonfinite value or unknown seed")
        i = SCENES.index(scene)
        total[i] += value
        count[i] += 1
    mask = count > 0
    n = int(mask.sum())
    mean = np.divide(total, count, out=np.zeros_like(total), where=mask)
    point = float(mean[mask].mean()) if n else None
    draws = sampling_plan()[1]
    denominator = draws @ mask.astype(float)
    samples = np.divide(100 * (draws @ mean), denominator, where=denominator > 0,
                        out=np.full(REPETITIONS, np.nan))
    lo, hi, valid = interval(samples, n)
    result = dict(clusters=n, estimate=None if point is None else round(100 * point, 12) or 0.0,
                  ci95_low=lo, ci95_high=hi, valid_draws=valid)
    return result


def ratio(numerators, denominators):
    """Pool eligible observations and use cluster totals for bootstrap ratio CIs."""
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    require(num.shape == den.shape == (len(SCENES),) and np.all((0 <= num) & (num <= den)),
            "Malformed ratio")
    draws = sampling_plan()[1]
    draw_den = draws @ den
    samples = np.divide(100 * (draws @ num), draw_den, where=draw_den > 0,
                        out=np.full(REPETITIONS, np.nan))
    n = int((den > 0).sum())
    lo, hi, valid = interval(samples, n)
    return dict(clusters=n, estimate=round(float(100*num.sum()/den.sum()), 12) if n else None,
                ci95_low=lo, ci95_high=hi, valid_draws=valid)


def scene_totals(data, name):
    counts = np.zeros(len(SCENES), dtype=np.int64)
    for r in data:
        counts[SCENES.index(int(r["scene"]))] += int(r[name]) if name else 1
    return counts


def detailed(summary, *, kind, name, metric, seed, subset, unit, n, num=None):
    return dict(kind=kind, name=name, metric=metric, seed=seed, subset=subset,
                unit=unit, n=n, numerator=num, **summary,
                draws=REPETITIONS, bootstrap_seed=BOOTSTRAP_SEED)
