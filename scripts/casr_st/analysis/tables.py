"""Validate de-identified evidence and derive all matched outcome tables."""
from __future__ import annotations

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

from .core import (CURRENT, MODES, NEW, OLD, PARAMS, PLAN, SCENES, SEEDS, TASK, check, digest, fraction,
                   group_by, ident, key, new_output, optional, parent, read_json, rows, seal, sha,
                   unique, verify_sums, write, write_json)
from .current import SCOPE
from .native import CATEGORIES, POSE_FIELDS, origin, variant
from .paired import METRICS, estimate, paired

ANCHORS = {"V": (38, 48), "D": (24, 40), "NF": (28, 33)}
SUBSETS = {"spatial": ("V", "V_SPAVG", "D", "D_SPAVG", "NF", "NF_SPAVG"),
           "temporal": ("V_CUR", "V_SHORT", "V", "NF_CUR", "NF_SHORT", "NF")}
EVENT_METRICS = ("first_probe_target", "selection_target", "no_clear_selection", "selection_after_read",
                 "early_target", "target_given_read", "placement", "correct_lift_without_success", "continuous")


def event_counts(contacts, name):
    counts = Counter(optional(c[name]) for c in contacts)
    check(set(counts) <= {None, -1, 0, 1}, f"invalid {name}")
    return dict(num=counts[1], den=counts[1]+counts[0], unknown=counts[-1], ineligible=counts[None])


def validate(models, episodes, contacts, *, complete=False):
    keys = {(m, s) for m in MODES for s in SEEDS}
    check(models.keys() <= keys and set(contacts) <= set(episodes), "unknown model or event")
    check(len({r["checkpoint_sha256"] for r in models.values()}) == len(models), "checkpoint reused across models")
    for (m, s), r in models.items():
        check(all(r[k] == v for k, v in variant(m).items()) and r["task"] == TASK and r["source"] == origin(m)
              and int(r["steps"]) == 8000 and int(r["batch"]) == 128 and int(r["params"]) == PARAMS[parent(m)]
              and sha(r["checkpoint_sha256"]), "wrong model identity, budget or capacity")
        baseline = models[parent(m), s]
        fields = ("split_sha256", "sensor_sha256", "order_sha256", "order_digest", "tau_digest", "noise_digest",
                  "stats_cm", "stats_cs", "stats_ym", "stats_ys", "init_sha256")
        check(all(r[k] == baseline[k] and sha(r[k]) for k in fields), f"unmatched initialization/streams {m}/{s}")
        if m.endswith("_SHORT"):
            check(r["cache_sha256"] != baseline["cache_sha256"], "Long cache supplied for Short")
        elif m in NEW:
            check(r["cache_sha256"] == baseline["cache_sha256"], "different Long cache")
    check(len({r["cache_sha256"] for r in models.values() if r["visual_sampling"] == "short"}) <= 1,
          "more than one Short feature bank")
    for k, r in episodes.items():
        m, s, scene = k
        expected = {**ident(k), **variant(m), "source": origin(m)}
        check(all(r[f] == str(v) for f, v in expected.items()) and (m, s) in models, f"out of grid {k}")
        model = models[m, s]
        check(sha(model["deploy_receipt_sha256"]) and r["revision"] == model["inference_git"]
              and r["checkpoint_sha256"] == model["checkpoint_sha256"], f"mixed model or deployment {k}")
        check(all(sha(r[f]) for f in (*POSE_FIELDS, "score_sha256", "receipt_sha256", "results_sha256",
                                      "trajectory_sha256", "requests_sha256", "first_noise_sha256")),
              f"missing evidence {k}")
        if r["stage"] == SCOPE:
            check(m in CURRENT and not contacts.get(k) and not any(r[f] for f in
                  ("first_read_request_t", "continuous", "placement", "arm_mae_mrad", "stable_i", "probes"))
                  and r["success"] in ("0", "1") and r["correct_lift"] in ("0", "1")
                  and int(r["success"]) == int(r["reason"] == "shared task success monitor")
                  and int(r["correct_lift"]) == bool(r["target_lift_i"])
                  and int(r["success"]) <= int(r["correct_lift"]) and int(r["requests"]) == (int(r["steps"])+3)//4,
                  f"invalid terminal-only reference {k}")
            continue
        check(r["success"] in ("0", "1") and r["correct_lift"] in ("0", "1")
              and int(r["success"]) == int(r["reason"] == "shared task success monitor")
              and int(r["correct_lift"]) == bool(r["target_lift_i"])
              and r["placement"] == (r["success"] if r["correct_lift"] == "1" else "")
              and int(r["success"]) == bool(r["stable_i"]) and int(r["requests"]) == (int(r["steps"])+3)//4
              and int(r["tactile_path"]) == (parent(m) != "V") and isfinite(float(r["arm_mae_mrad"])),
              f"invalid scoring {k}")
        group = contacts.get(k, [])
        check([int(c["event"]) for c in group] == list(range(1, int(r["probes"])+1)), "missing event")
        for metric in CATEGORIES:
            for field, count in event_counts(group, metric).items():
                check(count == int(r[f"{metric}_{field}"]), f"event denominator changed {k}")
    for mode, totals in ANCHORS.items():
        data = [e for e in episodes.values() if e["mode"] == mode]
        check(len(data) == 60 and tuple(sum(int(e[k]) for e in data) for k in METRICS) == totals,
              f"baseline anchors changed {mode}")
    check(sum(e["stage"] == SCOPE for e in episodes.values()) in (0, 120), "mixed Current sources")
    count = sum(k[0] in CURRENT for k in episodes)
    check(count in (0, 120), "incomplete Table 3 import")
    if complete:
        check(sum(k[0] in NEW for k in episodes) == 300, "release needs 300 complete ST episodes")


def metrics(data, contacts):
    limited = all(r["stage"] == SCOPE for r in data)
    for name in (METRICS if limited else (*METRICS, *EVENT_METRICS)):
        vals = event_counts(data, name)
        yield dict(metric=name, basis="episode", **fraction(vals["num"], vals["den"]),
                   unknown=vals["unknown"], ineligible=vals["ineligible"], median=None, unit="percent")
    if limited:
        return
    for name in CATEGORIES:
        vals = event_counts(contacts, name)
        yield dict(metric=name, basis="contact_event", **fraction(vals["num"], vals["den"]),
                   unknown=vals["unknown"], ineligible=vals["ineligible"], median=None, unit="percent")
    for name, unit in (("arm_mae_mrad", "mrad"), ("first_read_request_t", "20Hz_step"),
                       ("selection_request_t", "20Hz_step"), ("target_lift_i", "20Hz_step")):
        values = [float(e[name]) for e in data if e[name] != ""]
        yield dict(metric=name, basis="episode_median", num=None, den=len(values), pct=None, unknown=0,
                   ineligible=len(data)-len(values), median=median(values) if values else None, unit=unit)
    for name, field in (("first_readable", "first_read_request_t"), ("first_turn", "first_next_motion_request_t"),
                        ("first_rejection", "first_rejection_request_t"), ("clear_choice", "selection_request_t")):
        count = sum(bool(e[field]) for e in data)
        yield dict(metric=name, basis="episode", **fraction(count, len(data)), unknown=0,
                   ineligible=0, median=None, unit="percent")


def scores(episodes, events):
    table, stages = [], []
    for mode in MODES:
        for seed in ("all", *SEEDS):
            group = [e for (m, i, _), e in episodes.items() if m == mode and seed in ("all", i)]
            planned = 60 if seed == "all" else 20
            state = "complete" if len(group) == planned else "partial" if group else (
                "pending_table3" if mode in CURRENT else "pending")
            label = dict(task=TASK, source=origin(mode), mode=mode, **variant(mode), seed=seed,
                         status=state, planned=planned, n_episodes=len(group))
            entries = dict(label)
            for name in METRICS:
                values = {(int(e["scene"]), int(e["seed"])): int(e[name]) for e in group if e[name] != ""}
                ci = estimate(values)
                totals = fraction(sum(values.values()) if values else None, len(values))
                entries.update({name+"_"+k: v for k, v in totals.items()})
                entries.update({name+"_"+k: ci[k] for k in ("ci95_low_pp", "ci95_high_pp")})
            table.append(entries)
            if group:
                contacts = [c for e in group for c in events.get(key(e), ())]
                stages.extend(dict(label, **row) for row in metrics(group, contacts))
    return table, stages


def gaps(models, episodes):
    for k, e in episodes.items():
        if e["stage"] == SCOPE:
            yield dict(task=TASK, mode=k[0], seed=k[1], scene=k[2], kind="event_and_timing",
                       status="outside_current_export")
    for mode in MODES:
        for seed in SEEDS:
            missing = (mode, seed) not in models
            if missing:
                yield dict(task=TASK, mode=mode, seed=seed, scene=None, kind="model",
                           status="pending_table3" if mode in CURRENT else "no_training_receipt")
            for scene in SCENES:
                if (mode, seed, scene) not in episodes:
                    yield dict(task=TASK, mode=mode, seed=seed, scene=scene, kind="episode",
                               status="pending_table3" if mode in CURRENT else "no_scored_terminal")


def ablation(section, table, effects):
    for mode in SUBSETS[section]:
        for row in table:
            if row["mode"] != mode:
                continue
            stem = "S_" if section == "spatial" else "T_"
            contrast = stem + parent(mode)
            if mode in CURRENT:
                contrast = parent(mode) + "_long_minus_current"
            linked = {x["metric"]: x for x in effects if x["contrast"] == contrast
                      and x["subset"] == "all" and x["seed"] == row["seed"]}
            detail = dict(contrast=contrast if mode not in OLD else None)
            for metric in METRICS:
                for field in ("pairs", "delta_pp", "ci95_low_pp", "ci95_high_pp"):
                    detail[f"{metric}_paired_{field}"] = linked[metric][field] if mode not in OLD else None
            yield dict(row, **detail)


def build_tables(source, out, complete=False):
    verify_sums(source)
    meta = read_json(source / "source.json")
    check(meta["plan_sha256"] == digest(PLAN), "analysis plan mismatch")
    models = unique(rows(source / "models.csv"), lambda r: (r["mode"], int(r["seed"])))
    episodes = unique(rows(source / "per_episode.csv"), key)
    contacts = group_by(rows(source / "contacts.csv"), key)
    check(len(models) == meta["models"] and len(episodes) == meta["episodes"] and
          sum(map(len, contacts.values())) == meta["contacts"], "collection incomplete")
    if any(m in CURRENT for m, _ in models):
        check(sha(meta["current_sha256"]), "Table 3 seal missing")
    validate(models, episodes, contacts, complete=complete)
    per_seed, stages = scores(episodes, contacts)
    effects, cells, per_key = paired(episodes)
    write(out / "models.csv", models.values())
    write(out / "per_episode.csv", episodes.values())
    write(out / "per_seed.csv", per_seed)
    write(out / "stage_metrics.csv", stages)
    write(out / "paired_effects.csv", effects)
    write(out / "paired_lifts.csv", cells)
    write(out / "paired_keys.csv.gz", per_key)
    for section in SUBSETS:
        write(out / f"{section}_ablation.csv", ablation(section, per_seed, effects))
    write(out / "exceptions.csv", gaps(models, episodes), ("task", "mode", "seed", "scene", "kind", "status"))
    counts = Counter(r["source"] for r in episodes.values())
    write_json(out / "counts.json", dict(episodes=len(episodes), models=len(models), baseline=counts["baseline"],
                                         st44_45=counts["st44_45"], table3=counts["table3"],
                                         complete=counts["st44_45"] == 300))
    return models, episodes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    build_tables(args.source, new_output(args.out), args.complete)
    seal(args.out)
