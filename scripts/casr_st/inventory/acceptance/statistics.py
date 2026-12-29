"""Paired scene bootstrap from individual outcomes, without importing any analysis code."""
from functools import lru_cache
from itertools import product
from statistics import median

import numpy as np

from ..identity import CURRENT, OLD, TASK, require, sha
from .common import BOOT_SEED, DRAWS, METRICS, MODES, POSE, SCENE, SEEDS, model_spec
from .events import COUNTED

CONTRASTS = {
    "S_V": ("V", "V_SPAVG"),
    "S_D": ("D", "D_SPAVG"),
    "S_NF": ("NF", "NF_SPAVG"),
    "S_NF-S_D": ("NF", "NF_SPAVG", "D", "D_SPAVG"),
    "S_NF-S_V": ("NF", "NF_SPAVG", "V", "V_SPAVG"),
    "T_V": ("V", "V_SHORT"),
    "T_NF": ("NF", "NF_SHORT"),
    "T_NF-T_V": ("NF", "NF_SHORT", "V", "V_SHORT"),
    "V_short_minus_current": ("V_SHORT", "V_CUR"),
    "V_long_minus_current": ("V", "V_CUR"),
    "NF_short_minus_current": ("NF_SHORT", "NF_CUR"),
    "NF_long_minus_current": ("NF", "NF_CUR"),
    "NF-D": ("NF", "D"),
    "NF-V": ("NF", "V"),
}
CELLS = {(1, 1): "both", (1, 0): "left_only", (0, 1): "right_only", (0, 0): "neither"}
GROUPS = ("all", *SEEDS)
EVENTS = (*COUNTED, "new_motion_after_read")


@lru_cache(maxsize=1)
def bootstrap():
    # Each row is one common draw of scene IDs. Multiplicity is enough after
    # computing the equally weighted mean across available seeds of a scene.
    draws = np.random.default_rng(BOOT_SEED).integers(0, len(SCENE), size=(DRAWS, len(SCENE)))
    counts = np.stack([(draws == i).sum(axis=1) for i in range(len(SCENE))], axis=1).astype(float)
    counts.setflags(write=False)
    return counts, sha(draws.astype("<i8").tobytes())


def estimate(pairs):
    """Use the original 20-scene sampling frame even with incomplete coverage."""
    total, n = np.zeros(len(SCENE)), np.zeros(len(SCENE))
    for scene, value in pairs:
        j = SCENE.index(scene)
        total[j] += value
        n[j] += 1
    observed = n > 0
    result = dict(pairs=int(n.sum()), clusters=int(observed.sum()), delta_pp=None, pooled_delta_pp=None,
                  ci95_low_pp=None, ci95_high_pp=None, valid_draws=0)
    if not observed.any():
        return result
    means = np.divide(total, n, out=np.zeros_like(n), where=observed)
    result.update(delta_pp=float(means[observed].mean()*100), pooled_delta_pp=float(total.sum()*100/n.sum()))
    if result["clusters"] >= 2:
        weights, _ = bootstrap()
        denominator = weights @ observed
        valid = denominator > 0
        samples = (weights @ means)[valid] * 100 / denominator[valid]
        lo, hi = np.quantile(samples, (.025, .975), method="linear")
        result.update(ci95_low_pp=float(lo), ci95_high_pp=float(hi), valid_draws=len(samples))
    return result


def source(mode):
    return "baseline" if mode in OLD else "table3" if mode in CURRENT else "st44_45"


def seeds(group):
    return SEEDS if group == "all" else (group,)


def summarize(index):
    rates, stages = [], []
    for mode, group in product(MODES, GROUPS):
        keys = tuple(product((mode,), seeds(group), SCENE))
        rows = [index[k] for k in keys if k in index]
        status = ("complete" if len(rows) == len(keys) else "partial" if rows else
                  "pending_table3" if mode in CURRENT else "pending")
        base = dict(task=TASK, source=source(mode), mode=mode, **model_spec(mode), seed=group,
                    status=status, planned=len(keys), n_episodes=len(rows))
        rate = base.copy()
        for name in METRICS:
            estimate_row = estimate((r["scene"], r[name]) for r in rows)
            rate.update({name+"_num": sum(r[name] for r in rows) if rows else None,
                         name+"_den": len(rows), name+"_pct": estimate_row["delta_pp"],
                         name+"_ci95_low_pp": estimate_row["ci95_low_pp"],
                         name+"_ci95_high_pp": estimate_row["ci95_high_pp"]})
        rates.append(rate)
        if rows:
            stages.extend(stage_metrics(base, rows))
    return rates, stages


def stage_metrics(base, rows):
    def fraction(metric, basis, num, den, unknown, ineligible, missing):
        return dict(base, metric=metric, basis=basis, num=num, den=den, pct=100*num/den if den else None,
                    unknown=unknown, ineligible=ineligible, unobserved=missing, median=None, unit="percent")

    for metric in (*METRICS, "first_probe_target", "selection_target", "no_clear_selection",
                   "selection_after_read", "early_target", "target_given_read", "placement",
                   "correct_lift_without_success", "continuous", "first_readable", "first_turn",
                   "first_rejection", "clear_choice"):
        values = [r[metric] for r in rows if metric in r]
        den = values.count(1)+values.count(0)
        yield fraction(metric, "episode", values.count(1), den, values.count(-1),
                       values.count(None), len(rows)-len(values))
    for metric in EVENTS:
        eligible = [r for r in rows if metric+"_den" in r]
        counts = [sum(r[metric+"_"+k] for r in eligible) for k in ("num", "den", "unknown", "ineligible")]
        yield fraction(metric, "contact_event", *counts, len(rows)-len(eligible))
    for metric in ("arm_mae_mrad", "first_read_request_t", "selection_request_t", "target_lift_i"):
        eligible = [r[metric] for r in rows if metric in r]
        values = [v for v in eligible if v is not None]
        yield dict(base, metric=metric, basis="episode_median", num=None, den=len(values), pct=None, unknown=0,
                   ineligible=eligible.count(None), unobserved=len(rows)-len(eligible),
                   median=float(median(values)) if values else None, unit="mrad" if metric == "arm_mae_mrad" else "20Hz_step")


def matched(index, name):
    arms = CONTRASTS[name]
    for seed, scene in product(SEEDS, SCENE):
        group = [index[m, seed, scene] for m in arms if (m, seed, scene) in index]
        if len(group) != len(arms):
            continue
        def equal(key):
            return len({r[key] for r in group}) == 1
        require(equal("layout_sha256") and equal("first_noise_sha256"), "nominal scene or noise disagreement")
        differences = [k for k in POSE if not equal(k)]
        row = dict(contrast=name, arms="|".join(arms), seed=seed, scene=scene,
                   strict=int(not differences), different_fields="|".join(differences),
                   first_cameras_equal=int(equal("first_cameras_sha256")),
                   first_rgb_equal=int(equal("first_rgb_sha256")))
        for metric in METRICS:
            values = tuple(r[metric] for r in group)
            row[metric] = values
            row[metric+"_delta"] = sum(c*v for c, v in zip((1, -1, -1, 1), values))
        yield row


def contingency(rows, metric, direct):
    counts = dict.fromkeys(("left_num", "right_num", *CELLS.values(), "wins", "ties", "losses"))
    if not rows:
        return counts
    delta = [r[metric+"_delta"] for r in rows]
    counts.update(wins=sum(x > 0 for x in delta), ties=delta.count(0), losses=sum(x < 0 for x in delta))
    if direct:
        outcomes = [r[metric] for r in rows]
        counts.update({k: outcomes.count(v) for v, k in CELLS.items()})
        counts.update(left_num=counts["both"]+counts["left_only"], right_num=counts["both"]+counts["right_only"])
    return counts


def effects(index):
    summaries, pairs, lifts = [], [], []
    has_current = any(m in CURRENT for m, _, _ in index)
    for name, arms in CONTRASTS.items():
        direct = len(arms) == 2
        observations = list(matched(index, name))
        for obs in observations:
            pairs.append(dict(obs, **{k: "|".join(map(str, obs[k])) for k in METRICS}))
        for metric, group, subset in product(METRICS, GROUPS, ("all", "strict")):
            possible = len(seeds(group))*len(SCENE)
            common = [r for r in observations if r["seed"] in seeds(group)]
            strict = [r for r in common if r["strict"]]
            used = strict if subset == "strict" else common
            pending = not has_current and any(m in CURRENT for m in arms)
            status = ("pending_table3" if pending else "complete" if len(used) == possible
                      else "partial" if used else "unavailable")
            base = dict(contrast=name, arms="|".join(arms), kind="direct" if direct else "interaction",
                        metric=metric, seed=group, subset=subset, planned=possible, common_pairs=len(common),
                        strict_pairs=len(strict), status=status)
            field = metric+"_delta"
            result = estimate((r["scene"], r[field]) for r in used)
            summaries.append(dict(base, **contingency(used, metric, direct), **result,
                                  bootstrap_seed=BOOT_SEED, draws=DRAWS))
            if direct and used and metric == "success":
                for cell, label in CELLS.items():
                    selected = [r for r in used if r["correct_lift"] == cell]
                    # Each cell's contribution uses the full matched denominator.
                    result = estimate((r["scene"], r[field] if r["correct_lift"] == cell else 0) for r in used)
                    counts = contingency(selected, metric, True)
                    lifts.append(dict(base, lift=label, cell_n=len(selected),
                                      **{k: v or 0 for k, v in counts.items()}, **result))
    return summaries, pairs, lifts
