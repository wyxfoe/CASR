"""Episode and event denominators are intentionally separate."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .estimates import detailed, ratio, scene_totals
from .records import EVENTS, SEEDS, meta, require


def pct(num, den):
    return round(100 * num / den, 12) if den else None


def fraction(metric, basis, num, den, unknown, ineligible):
    return dict(metric=metric, basis=basis, num=num, den=den, unknown=unknown,
                ineligible=ineligible, pct=pct(num, den), median=None, unit="percent")


def stages(rows):
    """Recover counts from the released sufficient statistics without fabricating contacts."""
    for name in ("selection_target", "no_clear_selection", "correct_lift", "success",
                 "placement", "correct_lift_without_success", "continuous"):
        counts = Counter(r[name] for r in rows)
        require(set(counts) <= {"0", "1", "", "-1"}, f"Unexpected stage label {name}")
        yield fraction(name, "episode", counts["1"], counts["1"] + counts["0"],
                       counts["-1"], counts[""])
    for name in EVENTS:
        counts = [sum(int(r[name + "_" + fld]) for r in rows)
                  for fld in ("num", "den", "unknown", "ineligible")]
        yield fraction(name, "contact_event", *counts)
    yield dict(metric="arm_mae_mrad", basis="episode_median", num=None, den=len(rows),
               unknown=0, ineligible=0, pct=None,
               median=float(np.median([float(r["arm_mae_mrad"]) for r in rows])), unit="mrad")


def summarize(data, modes):
    overall, split, stage, bootstrap, hardware, failures = [], [], [], [], [], []
    for mode in modes:
        rows = [r for (m, _, _), r in data.items() if m == mode]
        devices = Counter(r["renderer"] for r in rows)
        for label, n in sorted(devices.items()):
            subset = [r for r in rows if r["renderer"] == label]
            hardware.append(dict(**meta(mode), renderer=label, n=n,
                                 distinct_seeds=len({r["seed"] for r in subset}),
                                 distinct_scenes=len({r["scene"] for r in subset}),
                                 mixed_within_mode=int(len(devices) > 1),
                                 registered=int(label != "unknown")))
        for seed in ("all", *SEEDS):
            block = [r for r in rows if seed == "all" or int(r["seed"]) == seed]
            labels = dict(**meta(mode), seed=seed)
            n = len(block)
            stage.extend(dict(**labels, **value) for value in stages(block))
            outcomes = Counter(r["stage"] for r in block)
            failures.append(dict(**labels, n=n, **{k: outcomes[k] for k in
                                 ("success", "no_correct_lift", "no_geometry", "no_release", "not_stable")}))
            require(sum(failures[-1][k] for k in outcomes) == n, "Unknown outcome category")
            row = dict(**labels, n=n)
            for name, field, conditional in (("correct_lift", "lift", False),
                                             ("success", "sr", False), ("placement", "placement", True)):
                eligible = [r for r in block if r["correct_lift"] == "1"] if conditional else block
                a = scene_totals(eligible, name)
                b = scene_totals(eligible, None)
                result = ratio(a, b)
                num, den = int(a.sum()), int(b.sum())
                row.update({field + "_num": num, field + "_den": den,
                            field + "_pct": result["estimate"], field + "_ci95_low": result["ci95_low"],
                            field + "_ci95_high": result["ci95_high"]})
                bootstrap.append(detailed(result, kind="absolute", name=mode, metric=name,
                                          seed=seed, subset="all", unit="percent", n=den, num=num))
            (overall if seed == "all" else split).append(row)
    return dict(absolute_results=overall, per_seed=split, stage_metrics=stage,
                hardware_summary=hardware, failure_stages=failures, bootstrap_summary=bootstrap)
