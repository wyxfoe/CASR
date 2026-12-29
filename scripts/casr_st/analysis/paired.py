"""Matched effects. Draw the same 20 scene clusters for every arm, metric and seed."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .core import ANALYSIS_SEED, DRAWS, SCENES, SEEDS, check, optional
from .native import POSE_FIELDS

METRICS = ("success", "correct_lift")
SPATIAL = {f"S_{m}": (m, m + "_SPAVG") for m in ("V", "D", "NF")}
TEMPORAL = {f"T_{m}": (m, m + "_SHORT") for m in ("V", "NF")}
ADDITIONAL = {f"{m}_{prefix}_minus_current": (m + suffix, m + "_CUR")
              for m in ("V", "NF") for prefix, suffix in (("short", "_SHORT"), ("long", ""))}
CONTRASTS = {
    **SPATIAL,
    "S_NF-S_D": SPATIAL["S_NF"] + SPATIAL["S_D"],
    "S_NF-S_V": SPATIAL["S_NF"] + SPATIAL["S_V"],
    **TEMPORAL,
    "T_NF-T_V": TEMPORAL["T_NF"] + TEMPORAL["T_V"],
    **ADDITIONAL,
    "NF-D": ("NF", "D"),
    "NF-V": ("NF", "V"),
}


@lru_cache(maxsize=1)
def draws():
    """Convert shared resamples into a count matrix, retaining missing-cell masks."""
    ids = np.random.default_rng(ANALYSIS_SEED).integers(0, len(SCENES), size=(DRAWS, len(SCENES)))
    mat = np.zeros((DRAWS, len(SCENES)), dtype=np.float64)
    np.add.at(mat, (np.arange(DRAWS)[:, None], ids), 1)
    mat.setflags(write=False)
    return mat


def estimate(values):
    """Equal weight for each represented scene. A missing training repeat is never zero."""
    total = np.zeros(len(SCENES))
    count = np.zeros(len(SCENES))
    for (scene, seed), value in values.items():
        check(seed in SEEDS and np.isfinite(value), "nonfinite paired observation")
        i = SCENES.index(scene)
        total[i] += value
        count[i] += 1
    mask = count > 0
    clusters = int(mask.sum())
    x = total / np.maximum(1, count)
    result = dict(pairs=len(values), clusters=clusters,
                  delta_pp=float(100*x[mask].mean()) if clusters else None,
                  pooled_delta_pp=100*sum(values.values())/len(values) if values else None,
                  ci95_low_pp=None, ci95_high_pp=None, valid_draws=0)
    if clusters >= 2:
        weights = draws()
        den = weights @ mask
        keep = den > 0
        delta = 100 * (weights @ x)[keep] / den[keep]
        lo, hi = np.percentile(delta, (2.5, 97.5), method="linear")
        result.update(ci95_low_pp=round(float(lo), 12), ci95_high_pp=round(float(hi), 12), valid_draws=int(keep.sum()))
    return result


def strict_identity(row):
    return tuple(row.get(k) for k in POSE_FIELDS)


def common(index, arms, metric):
    result = []
    for scene in SCENES:
        for seed in SEEDS:
            entries = [index.get((name, seed, scene)) for name in arms]
            if not all(entries):
                continue
            values = [optional(e[metric]) for e in entries]
            if None in values:
                continue
            check(all(v in (0, 1) for v in values), "not a binary outcome")
            check(len({e["first_noise_sha256"] for e in entries}) == 1, "first noise differs")
            poses = [strict_identity(e) for e in entries]
            match = all(all(p) for p in poses) and len(set(poses)) == 1
            direct = len(arms) == 2
            a, b, *other = values
            effect = a-b if direct else (a-b) - (other[0]-other[1])
            result.append(dict(scene=scene, seed=seed, strict=int(match), diff=effect, a=a, b=b,
                               c=other[0] if other else None, d=other[1] if other else None,
                               a_lift=optional(entries[0]["correct_lift"]), b_lift=optional(entries[1]["correct_lift"]),
                               first_rgb_equal=int(len({e["first_rgb_sha256"] for e in entries}) == 1)))
    return result


def joint(group):
    counts = {k: sum((r["a"], r["b"]) == k for r in group) for k in ((1, 0), (0, 1), (0, 0), (1, 1))}
    left, right = counts[1, 0], counts[0, 1]
    return dict(left_num=left+counts[1, 1], right_num=right+counts[1, 1], left_only=left, right_only=right,
                both=counts[1, 1], neither=counts[0, 0], wins=left, ties=len(group)-left-right, losses=right)


def breakdown(group):
    """Contributions over ALL matched pairs so cells add to the unconditioned success difference."""
    for a, b, label in ((1, 1, "both"), (1, 0, "left_only"), (0, 1, "right_only"), (0, 0, "neither")):
        cell = {(r["scene"], r["seed"]): r for r in group if (r["a_lift"], r["b_lift"]) == (a, b)}
        delta = {(r["scene"], r["seed"]): r["diff"] if (r["scene"], r["seed"]) in cell else 0
                 for r in group}
        yield dict(lift=label, cell_n=len(cell), **joint(list(cell.values())), **estimate(delta))


def paired(index):
    effects, cells, per_key = [], [], []
    for name, arms in CONTRASTS.items():
        direct = len(arms) == 2
        for metric in METRICS:
            pairs = common(index, arms, metric)
            label = dict(contrast=name, arms="|".join(arms), kind="direct" if direct else "interaction",
                         metric=metric)
            per_key.extend(dict(label, **p) for p in pairs)
            for seed in ("all", *SEEDS):
                block = [r for r in pairs if seed == "all" or r["seed"] == seed]
                planned = 60 if seed == "all" else 20
                for subset in ("all", "strict"):
                    selected = [r for r in block if subset == "all" or r["strict"]]
                    n = len(selected)
                    status = "complete" if n == planned else "exploratory" if n else (
                        "pending_table3" if name in ADDITIONAL and not block else "unavailable")
                    core = dict(label, seed=seed, subset=subset, planned=planned, common_pairs=len(block),
                                strict_pairs=sum(r["strict"] for r in block), status=status)
                    stats = estimate({(p["scene"], p["seed"]): p["diff"] for p in selected})
                    raw = joint(selected) if direct and n else dict.fromkeys(joint([]))
                    effects.append(dict(core, **raw, **stats, bootstrap_seed=ANALYSIS_SEED, draws=DRAWS))
                    if direct and metric == "success" and selected:
                        check(all(p["a_lift"] is not None and p["b_lift"] is not None for p in selected),
                              "lift breakdown requires known lift scores")
                        cells.extend(dict(core, **cell) for cell in breakdown(selected))
    return effects, cells, per_key
