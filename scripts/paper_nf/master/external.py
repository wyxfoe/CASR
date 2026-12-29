"""Compare existing native methods using the sealed episode/scene statistics."""
from __future__ import annotations

from statistics import mean

from paper_nf.B.common import NA, SCENES, SEEDS, bit, by, check, index, interval
from paper_nf.B.episodes import EVENTS
from paper_nf.B.paired import estimate
from paper_nf.B.stages import ratio, recog_stats, uni_stats

from .ledger import ACT, DP, FAMILY


def coerce(row):
    e = dict(row, success=bit(row["success"]))
    if row["queue"] != "U1":
        if not row.get("after_rejected"):
            for k in [n for n in row if n.startswith("after_")]:
                e.pop(k)
        n = int(e["probes"])
        for k in EVENTS:
            for f in ("num", "den", "unknown", "ineligible"):
                e[k+"_"+f] = int(row[k+"_"+f])
            check(0 <= e[k+"_num"] <= e[k+"_den"] and
                  n == sum(e[k+"_"+f] for f in ("den", "unknown", "ineligible")), (row["book"], k))
        lift = bit(e["correct_lift"])
        check(lift >= e["success"] and bool(e["target_lift_i"]) == bool(lift) and
              e["placement"] == (str(e["success"]) if lift else "") and
              bit(e["correct_lift_without_success"]) == lift-e["success"], row["book"])
    else:
        check(e["choice"] in ("rough", "plain") and bit(e["first_correct"]) ==
              (e["first_pad"] == e["goal"]), row["book"])
    return e


def summaries(rows):
    main, stages = [], []
    for (q, mode), group in by(rows, "queue", "mode").items():
        check(mode in FAMILY, mode)
        for seed in ("all", *SEEDS):
            part = [r for r in group if seed in ("all", r["seed"])]
            if not part:
                continue
            label = dict(queue=q, task=part[0]["task"], mode=mode, seed=seed)
            scenes = by(part, "scene")
            scores = [e["success"] for e in part]
            means = [mean(e["success"] for e in entries) for _, entries in sorted(scenes.items())]
            low, high = interval(means)
            seeds = {r["seed"] for r in part}
            check(len({r["model_version"] for r in part}) == 1, "mixed versions")
            main.append(dict(label, success_num=sum(scores), success_den=len(scores),
                             scenes=len(scenes), success_rate=mean(scores), ci95_low=low,
                             ci95_high=high, failures=scores.count(0), seeds=len(seeds),
                             model_version=part[0]["model_version"], planned=len(SCENES[q])*len(seeds)))
            strata = {"all": part}
            if q == "U1":
                for c in ("rough", "plain"):
                    strata[c] = [e for e in part if e["choice"] == c]
                    check(strata[c], "missing U1 class")
            for stratum, subset in strata.items():
                stats = uni_stats(subset) if q == "U1" else recog_stats(subset)
                stats["success"] = ratio([e["success"] for e in subset])
                if q == "U1" and stratum == "all":
                    for k in ("first_correct", "success"):
                        v = [ratio([e[k] for e in strata[c]])["value"] for c in ("rough", "plain")]
                        stats["balanced_"+k] = dict(num=None, den=2, value=mean(v), unit="fraction",
                                                    unknown=0, ineligible=0, basis="class_mean")
                for k, values in stats.items():
                    stages.append(dict(label, stratum=stratum, metric=k, n_episodes=len(subset), **values))
    return main, stages


def paired(external, internal, resets):
    ref = index(internal, "queue", "scene", "seed", "mode")
    ext = index(external, "book")
    pairs = []
    check(len(index(resets, "book", "internal")) == 4*len(ext), "incomplete external reset audit")
    for r in resets:
        e = ext[r["book"],]
        key = tuple(r[k] for k in ("queue", "scene", "seed", "internal"))
        a = ref[key]
        check(r["internal"] in ("NF", "D", "Full", "V") and e["mode"] == r["external"] and
              all(e[k] == r[k] for k in ("queue", "scene", "seed")), "reset key")
        kind = "choice" if r["queue"] == "U1" else "target_slot"
        check(e[kind] == a[kind], "target mismatch")
        deltas = [float(v) for k, v in r.items() if k.endswith(("_mm", "_mrad", "_quat")) and v != ""]
        check(len(deltas) == (8 if r["queue"] == "U1" else 12) and
              (not any(deltas)) == bool(bit(r["physical"])), "incomplete physical match")
        left, right = bit(a["success"]), bit(str(e["success"]))
        observed = e["source"] == "new"
        for k in ("agent_equal", "wrist_equal", "left_equal", "right_equal"):
            check((r[k] in ("0", "1")) == observed, "missing sensor comparison")
        pairs.append(dict(queue=e["queue"], scene=e["scene"], seed=e["seed"],
                          contrast=r["internal"]+"-"+e["mode"], left=left, right=right,
                          diff=left-right, strict=bit(r["physical"]), observed=int(observed),
                          rgb_equal=observed and bit(r["agent_equal"]) and bit(r["wrist_equal"]),
                          touch_equal=observed and bit(r["left_equal"]) and bit(r["right_equal"]),
                          noise_equal=False))
    for (q, contrast), group in by(pairs, "queue", "contrast").items():
        for subset in ("all", "strict"):
            for seed in ("all", *sorted({r["seed"] for r in group})):
                stat = estimate(group, subset, seed)
                used = [r for r in group if (seed == "all" or seed == r["seed"]) and
                        (subset == "all" or r["strict"])]
                n = sum(e["observed"] for e in used)
                # These are first-frame raw sensors. There is no comparable model-input or noise hash.
                stat.update(first_sensor_den=n, first_dual_rgb_equal=stat["rgb_equal"] if n else NA,
                            first_dual_touch_equal=stat["touch_equal"] if n else NA,
                            rgb_equal=NA, touch_equal=NA, noise_equal=NA)
                yield dict(queue=q, contrast=contrast, metric="success", primary=0,
                           analysis="external_descriptive", **stat)


def single_seed(main, stages):
    """Only the shared training seed. No implication that the physical states matched."""
    ref = index(stages, "queue", "mode", "seed", "stratum", "metric")
    for r in main:
        if r["queue"] != "U1" or r["seed"] != "0":
            continue
        row = dict(r, matching="nominal_scene_only")
        for c in ("rough", "plain"):
            for k in ("success", "first_correct"):
                val = ref["U1", r["mode"], "0", c, k]
                row[c+"_"+k] = f"{val['num']}/{val['den']}"
        for k in ("balanced_first_correct", "balanced_success", "strict_all", "all_mae_mrad_median"):
            row[k] = ref["U1", r["mode"], "0", "all", k]["value"]
        yield row


def compact(main, stages):
    """One line per method including failed episodes. Unsupported methods stay in coverage."""
    ref = index(stages, "queue", "mode", "seed", "stratum", "metric")
    for r in main:
        if r["seed"] != "all":
            continue
        q, mode = r["queue"], r["mode"]
        def show(key, group="all"):
            v = ref[q, mode, "all", group, key]
            return f"{v['num']}/{v['den']}" if int(v["den"]) else NA
        result = dict(queue=q, mode=mode, successes=show("success"), percent=round(100*float(r["success_rate"]), 2),
                      seeds=r["seeds"], scenes=r["scenes"])
        if q == "U1":
            for c in ("rough", "plain"):
                result[c], result[c+"_first_correct"] = show("success", c), show("first_correct", c)
            for k in ("balanced_first_correct", "balanced_success", "all_mae_mrad_median"):
                result[k] = ref[q, mode, "all", "all", k]["value"]
            result["continuous"] = show("strict_all")
        else:
            for k in ("no_clear_selection", "selection_target", "rejection", "reexploration", "later_correct",
                      "correct_lift", "placement", "correct_lift_without_success", "continuous"):
                result[k] = show(k)
            result["arm_mae_mrad_median"] = ref[q, mode, "all", "all", "arm_mae_mrad_median"]["value"]
        yield result
