"""Separate per-episode, conditional, per-contact and per-material denominators."""

from statistics import mean, median

from .common import SCENES, SEEDS, bit, by, check, equal, index, interval, read
from .episodes import EVENTS, modes

REC_RATES = (
    "first_probe_target selection_target no_clear_selection selection_after_read early_target "
    "target_given_read correct_lift placement correct_lift_without_success continuous"
).split()
UNI_RATES = ("first_correct", "strict_second", "strict_all")


def ratio(values):
    valid = [bit(str(v)) for v in values if v not in (None, "", "-1")]
    unknown = values.count("-1")
    return dict(num=sum(valid), den=len(valid), unknown=unknown, ineligible=len(values)-len(valid)-unknown,
                value=mean(valid) if valid else None, unit="fraction", basis="episode")


def time_summary(rows, key, unit, unknown=False):
    values = [float(e[key]) for e in rows if e[key] != ""]
    missing = len(rows) - len(values)
    return dict(num=None, den=len(values), unknown=missing if unknown else 0,
                ineligible=0 if unknown else missing, value=median(values) if values else None,
                unit=unit, basis="episode_median")


def after_metrics(row):
    result = {}
    if "after_later_choice" not in row:
        return result
    name = row["after_later_choice"]
    result["global_choice_issued_after_rejection"] = row["after_global_issued_after"]
    if name == "unknown":
        result.update({k: "-1" for k in ("later_choice", "later_correct", "later_different", "earlier_plan")})
    else:
        result["later_choice"] = int(name != "none")
        if name != "none":
            result.update(later_correct=row["after_correct"], later_different=row["after_different_object"],
                          earlier_plan=row["after_request_is_earlier"])
    return result


def recog_stats(rows):
    stats = {k: ratio([e[k] for e in rows]) for k in REC_RATES}
    for k in EVENTS:
        counts = {s: sum(e[f"{k}_{s}"] for e in rows) for s in ("num", "den", "unknown", "ineligible")}
        value = counts["num"] / counts["den"] if counts["den"] else None
        stats[k] = dict(counts, value=value, unit="fraction", basis="contact_event")
    for k, unit in (("first_touch_tick", "100Hz_tick"), ("first_read_request_t", "20Hz_step"),
                    ("selection_request_t", "20Hz_step"), ("target_lift_i", "20Hz_step"),
                    ("arm_mae_mrad", "mrad")):
        stats[k + "_median"] = time_summary(rows, k, unit, k.startswith("first_"))
    stats["contact_confirmed"] = ratio([1 if e["first_touch_tick"] else "-1" for e in rows])
    stats["touch_readable"] = ratio([1 if e["first_read_request_t"] else "-1" for e in rows])
    stats["selection_before_contact"] = ratio([
        int(e["selection_timing"] == "issued_before_first_touch") if e["first_touch_tick"] else "-1"
        for e in rows])
    later = [after_metrics(e) for e in rows]
    for k in ("global_choice_issued_after_rejection", "later_choice", "later_correct",
              "later_different", "earlier_plan"):
        stats[k] = ratio([e.get(k) for e in later])
    for slot in "012":
        stats[f"slot{slot}_success"] = ratio([e["success"] for e in rows if e["target_slot"] == slot])
    for stage in ("no_correct_lift", "no_geometry", "no_release", "not_stable"):
        stats[stage] = ratio([int(e["stage"] == stage) if not e["success"] else None for e in rows])
    return stats


def uni_stats(rows):
    stats = {k: ratio([e[k] for e in rows]) for k in UNI_RATES}
    stats["all_mae_mrad_median"] = time_summary(rows, "all_mae_mrad", "mrad")
    return stats


def summarize(rows, packet):
    groups = by(rows, "queue", "mode")
    reference = index(read(packet / "data/summary.csv"), "queue", "mode", "seed")
    main, stages = [], []
    for q in SCENES:
        for mode in modes(q):
            for seed in ("all", *SEEDS):
                group = [e for e in groups[q, mode] if seed == "all" or e["seed"] == seed]
                label = dict(queue=q, task=group[0]["task"], mode=mode, seed=seed)
                ref = reference[q, mode, seed]
                scores = [e["success"] for e in group]
                scenes = by(group, "scene")
                means = [mean(e["success"] for e in entries) for _, entries in sorted(scenes.items())]
                lo, hi = interval(means)
                row = dict(label, scenes=len(scenes), success_num=sum(scores), success_den=len(scores),
                           success_rate=mean(scores), ci95_low=lo, ci95_high=hi, failures=scores.count(0),
                           seeds=len({e["seed"] for e in group}), model_version="adaptive_v1",
                           planned=len(SCENES[q]) * (3 if seed == "all" else 1))
                for k in ("scenes", "success_num", "success_den", "success_rate", "planned"):
                    equal(row[k], ref[k], f"official summary {label} {k}")
                main.append(row)
                strata = {"all": group}
                if q == "U1":
                    strata.update({c: [e for e in group if e["choice"] == c] for c in ("rough", "plain")})
                for stratum, entries in strata.items():
                    stats = uni_stats(entries) if q == "U1" else recog_stats(entries)
                    stats["success"] = ratio([e["success"] for e in entries])
                    if q == "U1" and stratum == "all":
                        for k in ("first_correct", "success"):
                            rates = [ratio([e[k] for e in strata[c]])["value"] for c in ("rough", "plain")]
                            stats["balanced_" + k] = dict(num=None, den=2, unknown=0, ineligible=0,
                                                         value=mean(rates), unit="fraction", basis="class_mean")
                    for k, values in stats.items():
                        prefix = k if stratum == "all" else stratum + "_" + k
                        if prefix in ref:
                            equal(values["value"], ref[prefix], f"median or balanced {label} {prefix}")
                        if prefix + "_den" in ref:
                            for field in ("num", "den", "unknown", "ineligible", "rate"):
                                source = ref[prefix + "_" + field]
                                equal(values["value" if field == "rate" else field], source,
                                      f"stage {label} {prefix} {field}")
                        stages.append(dict(label, stratum=stratum, metric=k, n_episodes=len(entries), **values))
    check(len(main) == len(reference), "missing main-results row")
    return main, stages
