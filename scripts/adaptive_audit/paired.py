"""Paired development contrasts. A training repeat is nested in its scene."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np

from .core import MODES, SCENES, SEEDS, TM, UNI, check

CONTRASTS = ("Full-DPX", "Full-D", "Full-V", "Full-IS", "SD-SS", "Full-SD", "IS-SS",
             "Full-NH", "Full-NF", "Full-POS", "(Full-IS)-(SD-SS)")
RESAMPLES = 10000
BOOT_SEED = 20261229


def interval(values):
    """Percentile interval for the mean of equally weighted independent units."""
    if len(values) < 2:
        return None, None
    x = np.asarray(values, dtype=float)
    sample = np.random.default_rng(BOOT_SEED).choice(x, (RESAMPLES, len(x)))
    return np.percentile(sample.mean(axis=1), [2.5, 97.5]).tolist()


def reset_delta(a, b):
    """Compare recorded joints plus object and goal poses; q and -q are equivalent."""
    check(a.keys() == b.keys() and a, "missing reset fields")
    out = {}
    for key in a:
        left, right = (np.asarray(x[key], float) for x in (a, b))
        check(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(),
              "bad paired reset")
        if key.endswith("joints"):
            out[key+"_arm_mrad"] = float(abs(left[:7]-right[:7]).max()*1000)
            out[key+"_finger_mm"] = float(abs(left[7:]-right[7:]).max()*1000)
        else:
            q, r = left[..., 3:7], right[..., 3:7]
            sign = np.where((q*r).sum(-1, keepdims=True) < 0, -1, 1)
            out[key+"_mm"] = float(abs(left[..., :3]-right[..., :3]).max()*1000)
            out[key+"_quat"] = float(abs(q-sign*r).max())
    return out


def comparisons(episodes, plan):
    blocks = defaultdict(dict)
    for e in episodes:
        group = blocks[e["queue"], e["scene"], e["seed"]]
        check(e["mode"] not in group, "duplicate scored key")
        group[e["mode"]] = e
    pairs, differences, by_scene, summary = [], [], [], []
    for (queue, scene, seed), modes in sorted(blocks.items()):
        for a, b in combinations(sorted(modes), 2):
            left, right = modes[a], modes[b]
            diff = reset_delta(left["_poses"], right["_poses"])
            k = min(len(left["_noise"]), len(right["_noise"]))
            check(k and left["_noise"][:k] == right["_noise"][:k], "unpaired noise")
            differences.append(dict(queue=queue, scene=scene, seed=seed, a=a, b=b,
                                    matches_reset=not any(diff.values()), matched_plans=k, **diff))
    for queue, scenes in SCENES.items():
        available = MODES[UNI if queue == "U1" else TM]
        for contrast in CONTRASTS:
            arms = contrast.replace("(", "").replace(")", "").split("-")
            if not set(arms) <= set(available):
                continue
            metrics = ["success"]
            if queue != "U1":
                metrics += ["correct_lift", "correct_lift_without_success", "continuous"]
            else:
                metrics += ["first_correct", "strict_all"]
            for metric in metrics:
                label = dict(queue=queue, contrast=contrast,
                             primary=(queue, contrast, metric) == ("T2", "Full-DPX", "success"))
                rows = []
                for scene in scenes:
                    for seed in SEEDS:
                        block = blocks[queue, scene, seed]
                        group = [block.get(k) for k in arms]
                        if any(e is None or e.get(metric) is None for e in group):
                            continue
                        strict = all(not any(reset_delta(group[0]["_poses"], other["_poses"]).values())
                                     for other in group[1:])
                        vals = [int(e[metric]) for e in group]
                        contrast_value = sum(c*v for c, v in zip([1, -1, -1, 1], vals))
                        nominal = plan.scenes.get(scene, {})
                        prior = [i for i in nominal.get("duplicate_of", []) if i in scenes]
                        row = dict(**label, metric=metric, scene=scene, seed=seed, cluster=min([scene]+prior),
                                   target_slot=nominal.get("target_slot"), strict=strict,
                                   diff=contrast_value, **dict(zip(arms, vals)))
                        rows.append(row)
                        pairs.append(row)
                for subset in ("all", "strict"):
                    selected = [r for r in rows if subset == "all" or r["strict"]]
                    for seed in (*SEEDS, "all"):
                        matched = [r for r in selected if seed == "all" or r["seed"] == seed]
                        tag = dict(**label, metric=metric, subset=subset, seed=seed)
                        grouped = defaultdict(list)
                        for r in matched:
                            grouped[r["cluster"]].append(r["diff"])
                        units = []
                        for cluster, values in sorted(grouped.items()):
                            value = 100*sum(values)/len(values)
                            units.append(value)
                            if seed == "all":
                                by_scene.append(dict(**tag, cluster=cluster, n_pairs=len(values), delta_pp=value,
                                                     wins=values.count(1) if len(arms) == 2 else None,
                                                     ties=values.count(0),
                                                     losses=values.count(-1) if len(arms) == 2 else None))
                        lo, hi = interval(units)
                        ds = [r["diff"] for r in matched]
                        planned = len(scenes)*(3 if seed == "all" else 1)
                        summary.append(dict(**tag, planned=planned, pairs=len(matched),
                                            unmatched_or_ineligible=planned-len(rows if seed == "all" else
                                                                              [r for r in rows if r["seed"] == seed]),
                                            excluded_reset=sum(not r["strict"] for r in rows if
                                                               seed == "all" or r["seed"] == seed) if subset == "strict" else 0,
                                            clusters=len(units), wins=sum(d > 0 for d in ds), ties=ds.count(0),
                                            losses=sum(d < 0 for d in ds), delta_pp=np.mean(units) if units else None,
                                            pooled_delta_pp=100*np.mean(ds) if ds else None, ci95_low_pp=lo,
                                            ci95_high_pp=hi, **{k+"_num": sum(r[k] for r in matched) for k in arms}))
    return dict(paired=summary, paired_keys=pairs, paired_scenes=by_scene, reset_differences=differences)


def summarize(episodes):
    result = []
    for queue in SCENES:
        for mode in MODES[UNI if queue == "U1" else TM]:
            for seed in (*SEEDS, "all"):
                group = [e for e in episodes if e["queue"] == queue and e["mode"] == mode
                         and (seed == "all" or e["seed"] == seed)]
                n = len(group)
                row = dict(queue=queue, mode=mode, seed=seed, n=n,
                           planned=len(SCENES[queue])*(3 if seed == "all" else 1),
                           scenes=len({e["scene"] for e in group}))
                def rate(field, values):
                    valid = [v for v in values if v is not None and v != -1]
                    row.update({field+"_num": sum(map(int, valid)), field+"_den": len(valid),
                                field+"_ineligible": values.count(None), field+"_unknown": values.count(-1),
                                field+"_rate": sum(valid)/len(valid) if valid else None})
                def median(field):
                    valid = [e[field] for e in group if e[field] is not None]
                    row[field+"_median"] = float(np.median(valid)) if valid else None
                    row[field+"_n"] = len(valid)
                rate("success", [e["success"] for e in group])
                if queue == "U1":
                    for field in ("strict_second", "strict_all", "joint", "first_correct"):
                        rate(field, [e[field] for e in group])
                    for field in ("success", "first_correct"):
                        for choice in ("rough", "plain"):
                            rate(choice+"_"+field, [e[field] for e in group if e["choice"] == choice])
                        scores = [row[k+"_"+field+"_rate"] for k in ("rough", "plain")]
                        row["balanced_"+field] = sum(scores)/2 if None not in scores else None
                    for k in ("rewrite8_mrad", "jump8_mrad", "block2_mae_mrad", "all_mae_mrad"):
                        median(k)
                else:
                    for field in ("first_probe_target", "selection_target", "no_clear_selection",
                                  "correct_lift", "placement", "correct_lift_without_success",
                                  "selection_after_read", "continuous"):
                        rate(field, [e[field] for e in group])
                    for field in ("rejection", "reexploration", "repeated"):
                        for suffix in ("num", "den", "unknown", "ineligible"):
                            key = field+"_"+suffix
                            row[key] = sum(e[key] for e in group)
                        den = row[field+"_den"]
                        row[field+"_rate"] = row[field+"_num"]/den if den else None
                    for slot in range(3):
                        rate(f"slot{slot}_success", [e["success"] for e in group if e["target_slot"] == slot])
                    for category in ("issued_before_first_touch", "no_confirmed_contact", "vision_only_after_touch",
                                     "unknown_tactile_arrival", "issued_before_readable_touch",
                                     "issued_with_readable_touch", "no_clear_selection"):
                        row[category+"_n"] = sum(e["selection_timing"] == category for e in group)
                    row["contacts"] = sum(e["probes"] for e in group)
                    median("arm_mae_mrad")
                median("finger_mae_mm")
                result.append(row)
    return result
