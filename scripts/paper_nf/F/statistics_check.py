"""Independent per-seed denominator, scene bootstrap and 2x2 lift calculations."""

from collections import Counter, defaultdict

import numpy as np

from .common import SCENES, SEEDS, TAC, UNI, Key, check, index, read_csv, require


def aggregate(audited):
    groups = defaultdict(list)
    for key, row in audited.items():
        for seed in (key.seed, "all"):
            groups[key.queue, key.task, key.mode, seed].append((key.scene, row["success"]))
    output = []
    for (queue, task, mode, seed), trials in sorted(groups.items()):
        n = len(trials)
        hits = sum(ok for _, ok in trials)
        output.append(dict(queue=queue, task=task, mode=mode, seed=seed,
                           scenes=len({s for s, _ in trials}), success_num=hits,
                           success_den=n, success_rate=hits/n))
    return output


def interval(pairs):
    """Resample independent scenes after averaging across seeds within each scene."""
    by_scene = defaultdict(list)
    for scene, a, b in pairs:
        by_scene[scene].append(a - b)
    if not by_scene:
        return None, None, None
    means = np.array([np.mean(by_scene[k]) for k in sorted(by_scene)])
    random = np.random.default_rng(20261229)
    draws = random.choice(means, size=(10000, len(means))).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return 100 * means.mean(), 100 * lo, 100 * hi


def lift_counts(rows):
    counts = Counter()
    for r in rows:
        lift = (r["NF_lift"], r["D_lift"])
        result = (r["NF"], r["D"])
        require(all(l >= ok for l, ok in zip(lift, result)), "success without target lift")
        counts[lift, result] += 1
    both, nf, d, neither = (1, 1), (1, 0), (0, 1), (0, 0)
    return dict(both_lift=sum(counts[both, r] for r in (both, nf, d, neither)),
                both_finish=counts[both, both], only_NF_finish=counts[both, nf],
                only_D_finish=counts[both, d], neither_finish=counts[both, neither],
                only_NF_lift=counts[nf, nf]+counts[nf, neither], NF_finish_if_only=counts[nf, nf],
                only_D_lift=counts[d, d]+counts[d, neither], D_finish_if_only=counts[d, d],
                neither_lift=counts[neither, neither])


def comparisons(audited, reset_path):
    match = index(read_csv(reset_path),
                  lambda r: (r["queue"], r["scene"], r["seed"], *sorted((r["a"], r["b"]))),
                  "reset pairs")
    effects, cases, lifts = [], [], []
    for queue, scenes in SCENES.items():
        task = UNI if queue == "U1" else TAC
        contrasts = ["NF-D", "NF-V", "NF-Full", "Full-D"]
        if task == TAC:
            contrasts.append("Full-DPX")
        for contrast in contrasts:
            a, b = contrast.split("-")
            rows = []
            for scene in map(str, scenes):
                for seed in SEEDS:
                    left = audited[Key(queue, task, a, seed, scene)]
                    right = audited[Key(queue, task, b, seed, scene)]
                    reset = match[(queue, scene, seed, *sorted((a, b)))]["matches_reset"]
                    require(reset == str(task == TAC), "unexpected strict pairing coverage")
                    rows.append((scene, seed, reset == "True", left["success"], right["success"]))
                    if contrast == "NF-D" and task == TAC:
                        cases.append(dict(queue=queue, seed=seed, scene=scene, NF=left["success"],
                                          D=right["success"], NF_lift=left["correct_lift"],
                                          D_lift=right["correct_lift"]))
            for seed in ("all", *SEEDS):
                group = [r for r in rows if seed in ("all", r[1])]
                for subset in ("all", "strict"):
                    pairs = [(c, x, y) for c, _, matched, x, y in group
                             if subset == "all" or matched]
                    delta, lo, hi = interval(pairs)
                    wtl = Counter(x-y for _, x, y in pairs)
                    effects.append(dict(queue=queue, contrast=contrast, subset=subset, seed=seed,
                                        scenes=len({r[0] for r in pairs}), pairs=len(pairs),
                                        excluded_reset=len(group)-len(pairs),
                                        left_num=sum(r[1] for r in pairs),
                                        right_num=sum(r[2] for r in pairs),
                                        wins=wtl[1], ties=wtl[0], losses=wtl[-1],
                                        delta_pp=delta, ci95_low_pp=lo, ci95_high_pp=hi))
                if contrast == "NF-D" and task == TAC:
                    part = [r for r in cases if r["queue"] == queue and seed in ("all", r["seed"])]
                    lifts.append(dict(queue=queue, seed=seed, pairs=len(part), **lift_counts(part)))
    return effects, cases, lifts


def reference_checks(effects, lifts):
    full = {(r["queue"], r["contrast"], r["seed"]): r for r in effects if r["subset"] == "all"}
    for queue, contrast, a, b, wins, ties, losses, net in (
            ("T1", "NF-D", 8, 6, 5, 7, 3, [2, 0, 0]),
            ("T2", "NF-D", 20, 18, 10, 27, 8, [-3, 5, 0]),
            ("U1", "NF-D", 13, 9, 4, 11, 0, [1, 1, 2]),
            ("T2", "Full-DPX", 14, 12, 8, 31, 6, [-2, 0, 4])):
        check(full[queue, contrast, "all"], contrast, left_num=a, right_num=b,
              pairs=wins+ties+losses, wins=wins, ties=ties, losses=losses)
        require([full[queue, contrast, s]["wins"] - full[queue, contrast, s]["losses"]
                 for s in SEEDS] == net, f"{queue} {contrast} seed differences")
    t2 = next(r for r in lifts if r["queue"] == "T2" and r["seed"] == "all")
    check(t2, "T2 NF-D", both_lift=20, both_finish=10, only_NF_finish=6, only_D_finish=2,
          neither_finish=2, only_NF_lift=5, NF_finish_if_only=4, only_D_lift=10, D_finish_if_only=6)
