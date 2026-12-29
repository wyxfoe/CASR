"""Four-policy official outcomes and paired, scene-clustered development contrasts."""

from collections import Counter, defaultdict

import numpy as np

from .common import NA, PAPER, SCENES, SEEDS, TASK, index, require, write
from .receipts import public

STAT_SEED = 20261230
REPETITIONS = 10_000
CONTROLS = ("V", "act", "diffusion")


def value(x):
    return f"{x:.8f}".rstrip("0").rstrip(".") if abs(x) > 5e-9 else "0"


def rate(num, den):
    return value(100 * num / den) if den else NA


def count(rows):
    return sum(r["success"] for r in rows)


def cell(num, den):
    return f"{num}/{den} ({100*num/den:.1f}\\%)" if den else NA


def grouped(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["queue"], r["method"]].append(r)
    main, seeds, stages, by_seed = [], [], [], []
    for mode, label in PAPER.items():
        overview = {"method": label}
        for queue, scenes in SCENES.items():
            group = groups[queue, mode]
            meta = dict(task=TASK[queue], queue=queue, method=label)
            present = "|".join(map(str, sorted({r["seed"] for r in group}))) or NA
            totals = dict(train_seeds=present, successes=count(group) if group else NA,
                          valid=len(group) or NA, percent=rate(count(group), len(group)),
                          missing=len(scenes)*len(SEEDS)-len(group))
            overview.update({queue + "_" + name: v for name, v in totals.items()})
            stages.extend(stage_rows(group, meta, present))
            for seed in SEEDS:
                part = [r for r in group if r["seed"] == seed]
                seeds.append(dict(**meta, train_seed=seed, successes=count(part) if part else NA,
                                  valid=len(part) or NA, percent=rate(count(part), len(part)),
                                  missing=len(scenes)-len(part),
                                  checkpoint_sha256=part[0]["checkpoint_sha256"] if part else NA))
                by_seed.extend(stage_rows(part, meta, str(seed)))
        main.append(overview)
    return main, seeds, stages, by_seed


def stage_rows(group, meta, seeds):
    """Condition completion on an observed correct lift, even when auxiliary data are partial."""
    def metric(name, numerator, denominator, unknown):
        return dict(**meta, train_seeds=seeds, metric=name, numerator=numerator if denominator else NA,
                    denominator=denominator if group else NA, percent=rate(numerator, denominator),
                    observed_episodes=len(group) or NA, missing_auxiliary=unknown if group else NA)

    if meta["queue"] == "U1":
        known = [r for r in group if r["choice"] != NA]
        for texture in ("rough", "plain"):
            part = [r for r in known if r["choice"] == texture]
            yield metric("success_given_" + texture, count(part), len(part), len(group)-len(known))
    else:
        known = [r for r in group if r["correct_lift"] != NA]
        lifted = [r for r in known if r["correct_lift"] == 1]
        yield metric("correct_lift", len(lifted), len(known), len(group)-len(known))
        yield metric("success_given_correct_lift", count(lifted), len(lifted), len(group)-len(known))


def bootstrap(scene_deltas):
    """One independent unit per scene. Share the same resampling schedule for equal-sized groups."""
    x = np.asarray(scene_deltas, dtype=np.float64)
    require(x.ndim == 1 and len(x) and np.isfinite(x).all(), "invalid scene differences")
    rng = np.random.default_rng(STAT_SEED)
    indices = rng.integers(0, len(x), size=(REPETITIONS, len(x)))
    low, high = np.quantile(x[indices].mean(axis=1), (0.025, 0.975), method="linear")
    return tuple(value(100 * n) for n in (x.mean(), low, high))


def paired(rows):
    matched = index(rows, lambda r: (r["queue"], r["method"], r["seed"], r["scene"]))
    summary, detail = [], []
    for queue, scenes in SCENES.items():
        for mode in CONTROLS:
            meta = dict(task=TASK[queue], queue=queue, method="CASR", control=PAPER[mode])
            pairs, means = [], []
            for scene in scenes:
                local = []
                for s in SEEDS:
                    x = matched.get((queue, "NF", s, scene))
                    y = matched.get((queue, mode, s, scene))
                    if x and y:
                        local.append((s, x["success"], y["success"]))
                if not local:
                    continue
                pairs.extend(local)
                difference = sum(x-y for _, x, y in local)
                means.append(difference / len(local))
                detail.append(dict(**meta, scene_id=scene, train_seeds="|".join(str(s) for s, _, _ in local),
                                   pairs=len(local), success_delta=difference, delta_pp=rate(difference, len(local))))
            counts = Counter(x-y for _, x, y in pairs)
            n = len(pairs)
            left, right = sum(x for _, x, _ in pairs), sum(y for _, _, y in pairs)
            estimate, lo, hi = bootstrap(means) if means else (NA, NA, NA)
            row = dict(**meta, train_seeds="|".join(map(str, sorted({s for s, _, _ in pairs}))) or NA,
                       pairs=n or NA, scenes=len(means) or NA, casr_success=left if n else NA,
                       control_success=right if n else NA, wins=counts[1] if n else NA,
                       ties=counts[0] if n else NA, losses=counts[-1] if n else NA,
                       delta_pp=rate(left-right, n), scene_mean_delta_pp=estimate, ci95_low_pp=lo, ci95_high_pp=hi,
                       bootstrap_seed=STAT_SEED if n else NA, replicates=REPETITIONS if n else NA,
                       cluster="scene_id", pairing="same train_seed and scene_id",
                       interpretation=("descriptive only, measured poses after the initial grasp differ" if queue == "U1" else
                                       "descriptive only" if len(means) <= 5 else "same-domain development"))
            for seed in SEEDS:
                diff = [x-y for s, x, y in pairs if s == seed]
                row[f"s{seed}_pairs"] = len(diff) or NA
                row[f"s{seed}_success_delta"] = sum(diff) if diff else NA
                row[f"s{seed}_delta_pp"] = rate(sum(diff), len(diff))
            summary.append(row)
    return summary, detail


def start(caption, columns, headings):
    return [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
            r"\caption{" + caption + "}", r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule",
            *headings, r"\midrule"]


def finish(lines, note):
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
                  r"\begin{minipage}{0.98\linewidth}\footnotesize", note,
                  r"\end{minipage}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main_tex(rows):
    lines = start("Official development success by task and training seed.", "lccc", [
        r" & Texture Sorting & \multicolumn{2}{c}{Cap Retrieval} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-4}",
        r"Method & U1 & T1 & T2 \\"])
    for row in rows:
        cells = [row["method"]]
        for q in SCENES:
            n = row[q + "_valid"]
            if n == NA:
                cells.append(NA)
                continue
            score = cell(row[q + "_successes"], n)
            seeds = row[q + "_train_seeds"].replace("|", ",")
            cells.append(r"\shortstack{" + score + r"\\[-1pt]\scriptsize Seeds " + seeds + "}")
        lines.append(" & ".join(cells) + r" \\")
    return finish(lines, r"Each cell shows successes / valid episodes and percentage. "
                  r"U1 and T1 each use five scenes. T2 uses 15 further scenes in the same domain and "
                  r"shares each seed's checkpoint with T1. Measured U1 poses after the initial grasp vary "
                  r"across runs. N/A denotes unavailable evidence.")


def stage_tex(rows):
    lookup = index(rows, lambda r: (r["method"], r["queue"], r["metric"]))
    lines = start("Stage-specific development outcomes.", "lcccccc", [
        r" & \multicolumn{2}{c}{Texture Sorting (U1)} & \multicolumn{2}{c}{Cap Retrieval (T1)} "
        r"& \multicolumn{2}{c}{Cap Retrieval (T2)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Method & Rough & Plain & Lift & Finish & Lift & Finish \\"])
    for method in PAPER.values():
        cells = [method]
        for q in SCENES:
            names = ("success_given_rough", "success_given_plain") if q == "U1" else (
                "correct_lift", "success_given_correct_lift")
            for name in names:
                x = lookup[method, q, name]
                cells.append(f'{x["numerator"]}/{x["denominator"]}' if x["numerator"] != NA else NA)
        lines.append(" & ".join(cells) + r" \\")
    return finish(lines, r"Rough and Plain give successes by material. Lift counts correct target lifts among "
                  r"episodes with observed lift status. Finish counts official successes among those lifts. "
                  r"Missing auxiliary data are excluded only from the corresponding stage denominator. "
                  r"N/A denotes an unavailable or empty denominator.")


def paired_tex(rows):
    lines = start("Paired development outcomes for CASR minus each control.", "llrrrrr", [
        r"Group & Control & Pairs & W/T/L & $\Delta$ (pp) & 95\% interval & $\Delta n$ (s0/s1/s2) \\"])
    for row in rows:
        wtl = interval = delta = NA
        if row["pairs"] != NA:
            wtl = "/".join(str(row[p]) for p in ("wins", "ties", "losses"))
            interval = f'[{float(row["ci95_low_pp"]):+.1f}, {float(row["ci95_high_pp"]):+.1f}]'
            delta = f'{float(row["scene_mean_delta_pp"]):+.1f}'
        diffs = [row[f"s{s}_success_delta"] for s in SEEDS]
        counts = "/".join(NA if v == NA else f"{v:+d}" for v in diffs) if delta != NA else NA
        cells = [row["queue"], row["control"], str(row["pairs"]), wtl, delta, interval, counts]
        lines.append(" & ".join(cells) + r" \\")
    return finish(lines, r"Pairs share training seed and scene ID. W/T/L counts CASR wins, ties and losses. "
                  r"Percentage-point differences first average across seeds in each scene. Intervals use "
                  r"10,000 resamples of scenes with replacement (seed 20261230). U1 and T1 are descriptive. "
                  r"U1 poses after the initial grasp differ. T2 is a same-domain development group.")


def export(out, rows):
    order = list(PAPER)
    rows = sorted(rows, key=lambda r: (list(SCENES).index(r["queue"]), order.index(r["method"]),
                                       r["seed"], r["scene"]))
    detail = [public(r) for r in rows]
    video_fields = ("task", "method", "train_seed", "scene_id", "queue", "book", "source", "success",
                    "steps", "archive_ok", "video", "video_sha256", "video_decodable", "media_evidence", "limitation")
    if "terminal_recomputed" in rows[0]:
        video_fields += ("decoded_frames", "native_video_sha256", "native_decoded_frames", "ready_sha256")
    write(out / "sim_per_episode.csv", detail)
    write(out / "video_index.csv", ({field: r[field] for field in video_fields} for r in detail))
    main, per_seed, stages, stage_seeds = grouped(rows)
    pairs, scenes = paired(rows)
    for name, table in (("sim_main", main), ("sim_per_seed", per_seed), ("sim_paired", pairs),
                        ("sim_paired_scenes", scenes), ("sim_stages", stages), ("sim_stages_per_seed", stage_seeds)):
        write(out / f"{name}.csv", table)
    for name, table in (("sim_main", main_tex(main)), ("sim_stages", stage_tex(stages)),
                        ("sim_paired", paired_tex(pairs))):
        with (out / f"{name}.tex").open("x", encoding="utf-8") as dest:
            dest.write(table)
    return main
