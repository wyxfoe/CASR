"""Descriptive first-plan direction and within-scene paired Flow draws."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np

from s3_campaign_contract import LABELS, MODES, PAD, SCENES, require

DIRECTIONS = ("orange", "green", "undetermined")
PAIRS = tuple(combinations(MODES, 2))
DRAWS = 32


def direction(mrad):
    require(np.isfinite(mrad), "nonfinite J7 proxy")
    return "orange" if mrad < -1 else "green" if mrad > 1 else "undetermined"


def labels(scene):
    choice = LABELS[scene]
    return dict(choice=choice, goal=PAD[choice])


def changes(target, q0):
    delta = target.astype(float) - q0.astype(float)
    return dict(j1_mrad=1e3*delta[0], j7_mrad=1e3*delta[6], f1_um=1e6*delta[7])


def action_row(record, q0, result):
    """Absolute physical commands. k=8 and 16 use array indices 7 and 15."""
    s = record["scene"]
    row = {k: record[k] for k in ("mode", "scene", "draw")}
    row.update(**labels(s), q0_j1_rad=float(q0[0]), q0_j7_rad=float(q0[6]), q0_f1_m=float(q0[7]))
    for k in (8, 16):
        delta = changes(result["physical"][k-1], q0)
        row.update({f"d{axis}_{k}": val for axis, val in delta.items()})
        row[f"direction_{k}"] = direction(delta["j7_mrad"])
    row["target_match_8"] = int(row["direction_8"] == row["goal"])
    row.update({k: record[k] for k in ("eps_sha256", "packet_sha256", "observation_sha256",
                                      "weights_sha256", "physical_sha256", "prefix_sha256", "result_sha256")})
    return row


def initial_steps(row, q0, result):
    require(row["draw"] == 0, "initial steps require draw zero")
    fields = ("mode", "scene", "draw", "choice", "goal")
    for i, target in enumerate(result["physical"]):
        yield dict(**{k: row[k] for k in fields}, k=i+1, in_prefix=int(i < 8),
                   **{f"j{j+1}_rad": v for j, v in enumerate(target[:7])}, f1_m=target[7],
                   **{"d"+k: v for k, v in changes(target, q0).items()})


def paired_index(rows):
    index = {(r["mode"], r["scene"], r["draw"]): r for r in rows}
    expected = {(m, s, d) for m in MODES for s in SCENES for d in range(DRAWS)}
    require(len(rows) == len(index) and set(index) == expected, "missing, duplicate or unexpected key")
    hashes = set()
    for s in SCENES:
        fields = ("packet_sha256", "observation_sha256", "q0_j1_rad", "q0_j7_rad", "q0_f1_m")
        per_scene = [index[m, s, d] for d in range(DRAWS) for m in MODES]
        require(len({tuple(r[k] for k in fields) for r in per_scene}) == 1, "unpaired observations")
        for r in per_scene:
            require(labels(s) == {k: r[k] for k in ("choice", "goal")}
                    and r["direction_8"] == direction(r["dj7_mrad_8"])
                    and r["direction_16"] == direction(r["dj7_mrad_16"])
                    and r["target_match_8"] == int(r["direction_8"] == r["goal"]), "incorrect proxy or target")
        for d in range(DRAWS):
            eps = {index[m, s, d]["eps_sha256"] for m in MODES}
            require(len(eps) == 1 and hashes.isdisjoint(eps), "unpaired or duplicated noise")
            hashes.update(eps)
    return index


def distribution(rows, scene_count):
    n = scene_count*DRAWS
    require(len(rows) == n, "wrong denominator")
    counts = Counter(r["direction_8"] for r in rows)
    match = sum(r["target_match_8"] for r in rows)
    q1, med, q3 = np.quantile([r["dj7_mrad_8"] for r in rows], [.25, .5, .75], method="linear")
    result = dict(n_scenes=scene_count, draws=n, q1_mrad=q1, median_mrad=med, q3_mrad=q3,
                  iqr_mrad=q3-q1, target_count=match, target_rate=match/n)
    for k in DIRECTIONS:
        result[k + "_count"] = counts[k]
        result[k + "_rate"] = counts[k]/n
    # The unexecuted plan tail is descriptive only, with no second target score.
    tail = Counter(r["direction_16"] for r in rows)
    for k in DIRECTIONS:
        result[f"tail16_{k}_count"] = tail[k]
    if scene_count == 1:
        if len(counts) == 1:
            state = ("all_undetermined" if counts["undetermined"] else
                     "all_target" if match == n else "all_opposite")
        else:
            state = "both_directions" if counts["orange"] and counts["green"] else "includes_undetermined"
        result.update(draw0_mrad=rows[0]["dj7_mrad_8"], draw0_direction=rows[0]["direction_8"],
                      direction_pattern=state)
    return result


def pair_rows(index):
    for scene in SCENES:
        for d in range(DRAWS):
            same = {m: index[m, scene, d] for m in MODES}
            row = dict(scene=scene, draw=d, **labels(scene), eps_sha256=same["vision"]["eps_sha256"])
            for m, r in same.items():
                row[m + "_direction_8"] = r["direction_8"]
                row[m + "_dj7_mrad_8"] = r["dj7_mrad_8"]
            for a, b in PAIRS:
                row[f"{b}_minus_{a}_mrad"] = same[b]["dj7_mrad_8"] - same[a]["dj7_mrad_8"]
                row[f"{a}_{b}_differ"] = int(same[a]["direction_8"] != same[b]["direction_8"])
            row["all_same"] = int(len({r["direction_8"] for r in same.values()}) == 1)
            yield row


def comparison(index, scenes, a, b):
    pairs = [(index[a, s, d], index[b, s, d]) for s in scenes for d in range(DRAWS)]
    diff = sum(r["direction_8"] != t["direction_8"] for r, t in pairs)
    flips = sum({r["direction_8"], t["direction_8"]} == {"orange", "green"} for r, t in pairs)
    transitions = Counter((r["target_match_8"], t["target_match_8"]) for r, t in pairs)
    return dict(mode_a=a, mode_b=b, pairs=len(pairs), differing=diff, opposite=flips,
                one_undetermined=diff-flips, both_target=transitions[1, 1], only_a_target=transitions[1, 0],
                only_b_target=transitions[0, 1], neither_target=transitions[0, 0],
                median_b_minus_a_mrad=np.median([t["dj7_mrad_8"] - r["dj7_mrad_8"] for r, t in pairs]))


def summarize(rows):
    index = paired_index(rows)
    summary, classes, comparisons = [], [], []
    for group, scenes in [("scene", [s]) for s in SCENES] + [
            ("class", [s for s in SCENES if LABELS[s] == c]) for c in PAD]:
        header = dict(scene=scenes[0] if group == "scene" else None, **labels(scenes[0]))
        for mode in MODES:
            values = [index[mode, s, d] for s in scenes for d in range(DRAWS)]
            target = summary if group == "scene" else classes
            ids = header if group == "scene" else dict(scenes=" ".join(map(str, scenes)), **labels(scenes[0]))
            target.append(dict(mode=mode, **ids, **distribution(values, len(scenes))))
        for a, b in PAIRS:
            comparisons.append(dict(group=group, **header, **comparison(index, scenes, a, b)))
    return dict(initial_actions=[r for r in rows if r["draw"] == 0], noise_draws=rows,
                noise_summary=summary, noise_classes=classes, noise_pairs=list(pair_rows(index)),
                noise_comparisons=comparisons)
