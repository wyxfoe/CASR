"""Paired success and lift comparisons, including within-key differences in differences."""
from __future__ import annotations

from collections import Counter

from .estimates import BOOTSTRAP_SEED, REPETITIONS, detailed, estimate
from .records import CONTEXT, METRICS, POLICY, SCENES, SEEDS, require
from .resets import compare_reset, summary


def contrasts(modes):
    """Two arms mean A-B, four arms mean (A-B)-(C-D). No implicit sign reversal."""
    groups = {}
    for p in POLICY:
        groups.update({
            "spatial_minus_long_" + p: (p+"_SPAVG", p),
            "D_temporal_" + p: (p+"_SHORT", p),
            "current_minus_long_" + p: (p+"_CUR", p),
            "G_long_" + p: (p, p+"_CUR"),
            "G_short_" + p: (p+"_SHORT", p+"_CUR"),
        })
    for suffix in CONTEXT:
        groups["CASR_minus_Direct_" + (suffix.lstrip("_") or "LONG")] = ("NF"+suffix, "D"+suffix)
    for name, sample in (("I_long", "G_long"), ("I_short", "G_short"), ("I_sampling", "D_temporal")):
        groups[name] = groups[sample+"_NF"] + groups[sample+"_D"]
    return {k: v for k, v in groups.items() if set(v) <= set(modes)}


def difference(values):
    a, b, *other = values
    return a - b - (other[0] - other[1] if other else 0)


def keys(index, resets, contrast, arms):
    outcomes, pairs = [], []
    for scene in SCENES:
        for seed in SEEDS:
            query = [(m, seed, scene) for m in arms]
            data = [index[k] for k in query]
            poses = [resets[k] for k in query] if resets else []
            state = compare_reset(data, poses)
            label = dict(contrast=contrast, arms="|".join(arms), scene=scene, seed=seed)
            pairs.append(dict(**label, **state))
            row = dict(**label, strict=state["strict"], cross_device=state["cross_device"],
                       renderers=state["renderers"])
            for metric in METRICS:
                scores = [int(r[metric]) for r in data]
                for key, value in zip("abcd", scores + [None]*(4-len(scores))):
                    row[key+"_"+metric] = value
                row["delta_"+metric] = difference(scores)
            outcomes.append(row)
    return outcomes, pairs


def signs(rows, metric):
    if not rows:
        return dict(difference_n=None, positive=None, tied=None, negative=None)
    diffs = [r["delta_"+metric] for r in rows]
    return dict(difference_n=sum(diffs), positive=sum(i > 0 for i in diffs),
                tied=diffs.count(0), negative=sum(i < 0 for i in diffs))


def terms(rows, metric, interaction):
    result = {}
    for pos in "abcd":
        name = pos+"_"+metric
        result[pos+"_num"] = sum(r[name] for r in rows) if rows and rows[0][name] is not None else None
    both = neither = None
    if rows and not interaction:
        cell = Counter((r["a_"+metric], r["b_"+metric]) for r in rows)
        both, neither = cell[1, 1], cell[0, 0]
    return dict(**result, both=both, neither=neither)


def device_group(rows):
    if not rows or any(r["cross_device"] is None for r in rows):
        return "unknown"
    cross = sum(r["cross_device"] for r in rows)
    return "same" if not cross else "cross" if cross == len(rows) else "mixed"


def cell_summary(rows, base):
    """Decompose the success count gap into disjoint matched lift cells.

    Contributions use the full paired denominator. Within-cell percentages are
    descriptive with post-treatment selection, not causal placement effects.
    """
    total = 0
    for a, b, label in ((1, 1, "both"), (1, 0, "a_only"), (0, 1, "b_only"), (0, 0, "neither")):
        group = [r for r in rows if r["a_correct_lift"] == a and r["b_correct_lift"] == b]
        diffs = {(r["scene"], r["seed"]): r["delta_success"] for r in group}
        samples = {(r["scene"], r["seed"]): diffs.get((r["scene"], r["seed"]), 0) for r in rows}
        stats = estimate(samples)
        ca = sum(r["a_success"] for r in group)
        cb = sum(r["b_success"] for r in group)
        both = sum(r["a_success"] and r["b_success"] for r in group)
        total += ca - cb
        n = len(group)
        yield dict(**base, lift_cell=label, cell_n=n, pairs=len(rows), a_success=ca, b_success=cb,
                   both_success=both, a_success_only=ca-both, b_success_only=cb-both,
                   neither_success=n-ca-cb+both, success_difference_n=ca-cb,
                   a_cell_pct=100*ca/n if n else None, b_cell_pct=100*cb/n if n else None,
                   contribution_pp=stats["estimate"], ci95_low_pp=stats["ci95_low"],
                   ci95_high_pp=stats["ci95_high"], valid_draws=stats["valid_draws"])
    require(total == sum(r["delta_success"] for r in rows), "Lift cells do not sum to success difference")


def scene_summary(rows, arms, label, metric):
    for scene in SCENES:
        group = [r for r in rows if r["scene"] == scene]
        diff = signs(group, metric)
        yield dict(**label, metric=metric, scene=scene, pairs=len(group), strict=sum(r["strict"] for r in group),
                   device_group=device_group(group), **terms(group, metric, len(arms) == 4), **diff,
                   delta_pp=100*diff["difference_n"]/len(group))


def consistency(deltas):
    if None in deltas:
        return "unavailable"
    if all(x > 0 for x in deltas):
        return "all_positive"
    if all(x < 0 for x in deltas):
        return "all_negative"
    if all(x == 0 for x in deltas):
        return "all_zero"
    if min(deltas) == 0:
        return "nonnegative_with_ties"
    if max(deltas) == 0:
        return "nonpositive_with_ties"
    return "mixed"


def paired(data, modes, resets):
    effects, interactions, bootstrap, per_key, cells = [], [], [], [], []
    by_scene, directions, reset_pairs, reset_summary = [], [], [], []
    for contrast, arms in contrasts(modes).items():
        interaction = len(arms) == 4
        rows, poses = keys(data, resets, contrast, arms)
        reset_pairs.extend(poses)
        reset_summary.append(summary(poses))
        per_key.extend(rows)
        label = dict(contrast=contrast, arms="|".join(arms))
        for metric in METRICS:
            by_scene.extend(scene_summary(rows, arms, label, metric))
            for scope in ("all", "strict"):
                eligible = [r for r in rows if scope == "all" or r["strict"]]
                seed_deltas = []
                for seed in ("all", *SEEDS):
                    core = dict(**label, subset=scope, seed=seed)
                    group = [r for r in eligible if seed == "all" or r["seed"] == seed]
                    plan = len(SCENES) * (len(SEEDS) if seed == "all" else 1)
                    if not interaction and metric == "success" and group:
                        cells.extend(cell_summary(group, core))
                    stats = estimate({(r["scene"], r["seed"]): r["delta_"+metric] for r in group})
                    diff = signs(group, metric)
                    n = len(group)
                    if seed != "all":
                        seed_deltas.append(stats["estimate"])
                    result = dict(**core, metric=metric, device_group=device_group(group), planned=plan, pairs=n,
                                  strict_pairs=sum(r["strict"] for r in group),
                                  status="unavailable" if not n else "complete" if n == plan else "restricted",
                                  **terms(group, metric, interaction),
                                  wins=diff["positive"], ties=diff["tied"], losses=diff["negative"],
                                  difference_n=diff["difference_n"], clusters=stats["clusters"],
                                  delta_pp=stats["estimate"],
                                  pooled_delta_pp=round(100*diff["difference_n"]/n, 12) if n else None,
                                  ci95_low_pp=stats["ci95_low"], ci95_high_pp=stats["ci95_high"],
                                  valid_draws=stats["valid_draws"], draws=REPETITIONS,
                                  bootstrap_seed=BOOTSTRAP_SEED)
                    (interactions if interaction else effects).append(result)
                    bootstrap.append(detailed(stats, kind="interaction" if interaction else "paired",
                                              name=contrast, metric=metric, seed=seed, subset=scope,
                                              unit="pp", n=n, num=diff["difference_n"]))
                directions.append(dict(**label, metric=metric, subset=scope, seed0_pp=seed_deltas[0],
                                       seed1_pp=seed_deltas[1], seed2_pp=seed_deltas[2],
                                       sign_pattern=consistency(seed_deltas)))
    result = dict(paired_effects=effects, paired_outcomes=per_key, paired_lifts=cells,
                  per_scene=by_scene, seed_directions=directions, bootstrap_summary=bootstrap,
                  reset_pairs=reset_pairs, reset_comparison=reset_summary)
    if interactions:
        result["interaction_effects"] = interactions
    return result
