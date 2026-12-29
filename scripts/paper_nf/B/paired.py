"""Equal-scene paired effects, including all sealed and NF development contrasts."""

import json
from itertools import combinations, product
from statistics import mean

from .common import KEY, SCENES, SEEDS, bit, by, check, equal, index, interval, read
from .episodes import modes, physical_pairs

ORIGINAL = (
    "Full-DPX", "Full-D", "Full-V", "Full-IS", "SD-SS", "Full-SD", "IS-SS",
    "Full-NH", "Full-NF", "Full-POS", "(Full-IS)-(SD-SS)",
)
SUPPLEMENT = ("NF-V", "NF-D", "NF-Full", "D-V", "(Full-D)-(NF-V)")
EFFECT_KEY = ("queue", "contrast", "metric", "subset", "seed")


def signs(values):
    return dict(wins=sum(v > 0 for v in values), ties=values.count(0), losses=sum(v < 0 for v in values))


def scene_units(pairs, field):
    groups = by(pairs, "scene")
    return [100 * sum(p[field] for p in group) / len(group) for _, group in sorted(groups.items())]


def estimate(planned, subset, seed):
    eligible = [p for p in planned if seed == "all" or seed == p["seed"]]
    kept = [p for p in eligible if subset == "all" or p["strict"]]
    values = [p["diff"] for p in kept]
    units = scene_units(kept, "diff")
    low, high = interval(units)
    excluded = len(eligible) - len(kept)
    return dict(subset=subset, seed=seed, planned=len(eligible), pairs=len(kept), clusters=len(units),
                excluded_reset=excluded, unpaired_reason="pre_move_reset_mismatch" if excluded else "none",
                **signs(values), **{"cluster_" + k: v for k, v in signs(units).items()},
                delta_pp=round(mean(units), 12) if units else None,
                pooled_delta_pp=100*mean(values) if values else None,
                ci95_low_pp=low, ci95_high_pp=high,
                left_num=sum(p["left"] for p in kept) if kept else None,
                right_num=sum(p["right"] for p in kept) if kept else None,
                **{k: sum(p[k] for p in kept) for k in ("strict", "rgb_equal", "touch_equal", "noise_equal")})


def pair_record(queue, scene, seed, arms, entries, checks, field):
    matches = [checks[queue, scene, seed, a, b] for a, b in combinations(sorted(arms), 2)]
    left, right, *other = [bit(str(e[field])) for e in entries]
    if other:
        left -= right
        right = other[0] - other[1]
    r = dict(scene=scene, seed=seed, left=left, right=right, diff=left-right,
             strict=all(bit(p["physical"]) for p in matches))
    for k in ("rgb", "touch", "noise"):
        r[k + "_equal"] = all(bit(p[k]) for p in matches)
    if queue != "U1" and len(arms) == 2 and field == "success":
        r["lift"] = tuple(bit(e["correct_lift"]) for e in entries)
    return r


def lift_breakdown(queue, contrast, pairs):
    """Each component uses the full pair denominator. Components sum to the total success effect."""
    for seed in ("all", *SEEDS):
        group = [p for p in pairs if seed == "all" or p["seed"] == seed]
        for pattern, title in (((1, 1), "both"), ((1, 0), "left_only"),
                               ((0, 1), "right_only"), ((0, 0), "neither")):
            cells = [p for p in group if p["lift"] == pattern]
            # Zero outside the cell, so contrast components compare the same set of keys.
            units = scene_units([dict(p, part=p["diff"] if p["lift"] == pattern else 0)
                                 for p in group], "part")
            lo, hi = interval(units)
            yield dict(queue=queue, contrast=contrast, seed=seed, lift=title, pairs=len(group),
                       cell_n=len(cells), both_success=sum(p["left"] == p["right"] == 1 for p in cells),
                       left_only_success=sum(p["diff"] > 0 for p in cells),
                       right_only_success=sum(p["diff"] < 0 for p in cells),
                       neither_success=sum(p["left"] == p["right"] == 0 for p in cells),
                       contribution_pp=round(mean(units), 12), ci95_low_pp=lo, ci95_high_pp=hi)


def validate(effects, packet):
    computed = index(effects, *EFFECT_KEY)
    for row in read(packet / "data/paired.csv"):
        current = computed[tuple(row[k] for k in EFFECT_KEY)]
        for k in ("pairs", "planned", "clusters", "excluded_reset", "wins", "ties", "losses",
                  "cluster_wins", "cluster_ties", "cluster_losses", "delta_pp",
                  "pooled_delta_pp", "ci95_low_pp", "ci95_high_pp"):
            equal(row[k], current[k], f"sealed contrast {row['contrast']} {k}")
    aliases = dict(scenes="clusters", low_pp="ci95_low_pp", high_pp="ci95_high_pp", pooled_pp="pooled_delta_pp")
    for row in read(packet / "comparison/effects.csv"):
        current = computed[row["queue"], row["contrast"], "success", row["subset"], row["seed"]]
        for k in ("pairs", "scenes", "wins", "ties", "losses", "delta_pp", "pooled_pp", "low_pp", "high_pp"):
            equal(row[k], current[aliases.get(k, k)], f"NF comparison {row['contrast']} {k}")


def paired(rows, packet):
    protocol = json.loads((packet / "data/protocol.json").read_bytes())
    check(tuple(protocol["secondary"]) == ORIGINAL[1:] and
          protocol["primary"] == "T2 Full - DPX official success", "contrast registry")
    lookup = index(rows, *KEY)
    checks = physical_pairs(packet)
    effects, lifts, scenes = [], [], []
    for q, ids in SCENES.items():
        metrics = ("success", "first_correct", "strict_all") if q == "U1" else (
            "success", "correct_lift", "correct_lift_without_success", "continuous")
        for contrast in (*ORIGINAL, *SUPPLEMENT):
            arms = contrast.replace("(", "").replace(")", "").split("-")
            if not set(arms) <= set(modes(q)):
                continue
            for field in metrics:
                pairs = []
                for s, seed in product(ids, SEEDS):
                    entries = [lookup[q, str(s), seed, m] for m in arms]
                    pairs.append(pair_record(q, str(s), seed, arms, entries, checks, field))
                for subset, seed in product(("all", "strict"), ("all", *SEEDS)):
                    primary = (q, contrast, field, subset, seed) == ("T2", "Full-DPX", "success", "all", "all")
                    summary = estimate(pairs, subset, seed)
                    if len(arms) == 4:
                        summary.update(left_num=None, right_num=None)
                    effects.append(dict(queue=q, contrast=contrast, metric=field, primary=int(primary),
                                        analysis="original" if contrast in ORIGINAL else "development",
                                        **summary))
                if field == "success":
                    if len(arms) == 2 and q != "U1":
                        lifts.extend(lift_breakdown(q, contrast, pairs))
                    for (scene,), group in by(pairs, "scene").items():
                        values = [p["diff"] for p in group]
                        scenes.append(dict(queue=q, contrast=contrast, scene=scene,
                                           strict_pairs=sum(p["strict"] for p in group),
                                           **signs(values), delta_pp=100*mean(values),
                                           **{"diff_s" + p["seed"]: p["diff"] for p in group}))
    validate(effects, packet)
    return effects, lifts, scenes
