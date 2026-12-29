"""Independent paired and descriptive statistics for the fixed Cap Retrieval subset.

All quantities below are in probability units. None is never coerced to zero.
Ranking, selecting observations and fitting thresholds play no part in this audit.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .common import TIMES, by_key, check, rows, safe_child

ESTIMATES = ("main", "tau0", "all16")
MODES = ("V", "NF")
SLOTS = ("E", "agent_late", "wrist_early", "wrist_late")
SIGNED = SLOTS + ("target", "distractor", "target_cond", "distractor_cond")
METRICS = tuple(mode + "_" + metric for mode in (*MODES, "NF_minus_V", "source")
                for metric in SIGNED) + ("tv64", "tv_early")
SCOPE = {"scene_seed": ("scene", "train_seed"), "scene": ("scene",), "source": ("source_mode",),
         "scene_equal": ()}
THRESHOLD = 1e-12


def minus(a, b):
    return None if a is None or b is None else a - b


def tv(a, b):
    """The TV distance between two probability vectors equals one minus their overlap."""
    check(len(a) == len(b) > 0 and min(min(a), min(b)) >= 0, "incompatible probability arrays")
    check(all(abs(math.fsum(v) - 1) < THRESHOLD for v in (a, b)), "invalid TV denominator")
    return max(0., 1. - math.fsum(map(min, a, b)))


def conditional(v):
    w = v[:16]
    total = math.fsum(w)
    return [float(p) / total for p in w] if total > THRESHOLD else None


def distances(a, b):
    if a is None or b is None:
        return None, None
    ca, cb = conditional(a), conditional(b)
    return tv(a, b), tv(ca, cb) if ca is not None and cb is not None else None


def describe(v, places):
    point = dict.fromkeys(SIGNED)
    if v is None:
        return point
    check(len(v) == 64 and min(v) >= 0 and abs(math.fsum(v) - 1) < THRESHOLD, "history must sum to one")
    for i, name in enumerate(SLOTS):
        point[name] = math.fsum(v[16 * i:16 * (i + 1)])
    if places:
        check(set(places) == {"target", "distractor"} and len(set(places.values())) == 2, "unusable ROI")
        local = conditional(v)
        for name, index in places.items():
            check(0 <= index < 16, "object outside early slot")
            point[name] = float(v[index])
            point[name + "_cond"] = local[index] if local is not None else None
    return point


def allowed(captures):
    if any(m not in captures or not captures[m]["complete"] for m in MODES):
        return False
    v, nf = (captures[m] for m in MODES)
    for k in ("archive_key", "request_t", "scene", "train_seed", "source_mode", "noise_id",
              "common_sha256", "device", "revision", "precision", "torch"):
        check(v[k] == nf[k], "mismatched pair " + k)
    check(set(v["common_sha256"]) == {"rgb", "state", "length", "noise"}, "missing common fields")
    check([v["replay_mode"], nf["replay_mode"]] == list(MODES) and
          {v["role"], nf["role"]} == {"self", "cross"} and
          next(x["self_verified"] for x in (v, nf) if x["role"] == "self") and
          all(x["verified"] and x["n_positions"] == 16 for x in (v, nf)), "pair eligibility")
    return True


def sample(tr, t, banks, pair, places):
    out = {name: tr[name] for name in ("archive_key", "scene", "train_seed", "source_mode")}
    out.update(request_t=t, paired=int(pair), roi_eligible=int(bool(places)))
    mode = tr["source_mode"]
    for m in MODES:
        for name, value in describe(banks.get(m), places).items():
            out[m + "_" + name] = value
            if m == mode:
                out["source_" + name] = value
    for name in SIGNED:
        out["NF_minus_V_" + name] = minus(out["NF_" + name], out["V_" + name]) if pair else None
    out["tv64"], out["tv_early"] = distances(banks["V"], banks["NF"]) if pair else (None, None)
    return out


def interval(a, b):
    out = {k: a[k] for k in ("archive_key", "scene", "train_seed", "source_mode")}
    check(all(b[k] == v for k, v in out.items()) and a["request_t"] == 48 and b["request_t"] in (52, 56),
          "invalid or mixed trajectory contrast")
    out.update(end_t=b["request_t"], paired=int(a["paired"] and b["paired"]))
    for field in METRICS:
        out[field] = minus(b[field], a[field])
    if out["paired"]:
        for name in SIGNED:
            direct = minus(out["NF_" + name], out["V_" + name])
            close(out["NF_minus_V_" + name], direct, "difference of changes")
    return out


def mean(values):
    items = list(values)
    return math.fsum(items) / len(items) if items else None


def balance(group, field):
    """Average available trajectories per seed and scene. Each scene gets one final vote."""
    valid = [item for item in group if item[field] is not None and
             (field.startswith("source_") or item["paired"])]
    data = defaultdict(lambda: defaultdict(list))
    for item in valid:
        data[item["scene"]][item["train_seed"]].append(item[field])
    vals = [item[field] for item in valid]
    return dict(n_tracks=len(valid), n_groups=sum(map(len, data.values())), n_scenes=len(data),
                tracks_planned=len(group), groups_planned=len({(r["scene"], r["train_seed"]) for r in group}),
                scenes_planned=len({r["scene"] for r in group}), positive=sum(v > 0 for v in vals),
                negative=sum(v < 0 for v in vals), zero=vals.count(0), trajectory_mean=mean(vals),
                value=mean(mean(map(mean, seeds.values())) for seeds in data.values()))


def expected_summary(samples, changes, estimate):
    for phase, items, tag in (("request", samples, "request_t"), ("change", changes, "end_t")):
        for scope, axes in SCOPE.items():
            buckets = defaultdict(list)
            for item in items:
                key = (estimate, phase, str(item[tag]), scope,
                       *(item[k] if k in axes else "" for k in ("scene", "train_seed", "source_mode")))
                buckets[key].append(item)
            for index, group in buckets.items():
                for name in METRICS:
                    population = "source_only" if name.startswith("source_") else "paired"
                    yield (*index, name, population), balance(group, name)


def close(observed, expected, tag):
    if expected is None:
        check(observed is None or observed == "", "missing value filled in " + tag)
    elif isinstance(expected, str):
        check(observed == expected, "incorrect label " + tag)
    else:
        check(observed is not None and observed != "" and abs(float(observed) - expected) < THRESHOLD,
              f"numeric disagreement {tag} {observed} vs {expected}")


def validate_table(path, fields, expected):
    remaining = dict(expected)
    count = len(remaining)
    for row in rows(path):
        index = tuple(row[k] for k in fields)
        check(index in remaining, "missing, extra or repeated row " + str(index))
        for k, v in remaining.pop(index).items():
            close(row[k], v, path.name + " " + k)
    check(not remaining, "short table " + path.name)
    return count


def estimates(tracks, records):
    """Compute within-source movement separately from the paired estimand."""
    summaries, tables, temporal, requested = {}, {}, [], []
    for est in ESTIMATES:
        samples, deltas = [], []
        for track in tracks:
            key, src = track["archive_key"], track["source_mode"]
            points, hist = {}, {}
            for t in TIMES:
                captures, reduced, places = records[key, t]
                current = {mode: reductions[est]["hist"] for mode, reductions in reduced.items() if est in reductions}
                hist[t] = current.get(src)
                pair = allowed(captures)
                item = sample(track, t, current, pair, places)
                for m in MODES:
                    block = captures.get(m, {})
                    item[m + "_job"] = block.get("job_id")
                    item[m + "_positions"] = block.get("n_positions")
                samples.append(item)
                points[t] = item
                if est == "main":
                    requested.append(item)
            for end in (52, 56):
                move = interval(points[48], points[end])
                deltas.append(move)
                initial, final = points[48], points[end]
                tv64, tv_e = distances(hist[48], hist[end])
                temporal.append(dict(archive_key=key, scene=track["scene"], train_seed=track["train_seed"],
                                     source_mode=src, estimate=est, end_t=end,
                                     E48=initial["source_E"], E_end=final["source_E"], change_E=move["source_E"],
                                     temporal_tv64=tv64, temporal_tv_within_early=tv_e,
                                     paired=move["paired"], interaction_E=move["NF_minus_V_E"]))
        tables[est] = (samples, deltas)
        summaries.update(expected_summary(samples, deltas, est))
    return tables, summaries, temporal, requested


def verify_matrices(folder, records):
    """Check matrix orientation, grid index, sign, scope and scale on every emitted entry."""
    expected = {}
    for (key, t), (meta, reductions, _) in records.items():
        for est in ESTIMATES:
            vectors = {m: data[est] for m, data in reductions.items() if est in data}
            paired = allowed(meta)
            if paired:
                vectors["diff"] = {bank: vectors["NF"][bank] - vectors["V"][bank] for bank in ("hist", "cur")}
            for mode, blocks in vectors.items():
                for bank in ("hist", "cur"):
                    for offset in range(0, len(blocks[bank]), 16):
                        slots = 2 if bank == "hist" else 1
                        camera = ("agent", "wrist")[offset // (16 * slots)]
                        slot = ("early", "late")[offset // 16 % 2] if slots == 2 else "current"
                        path = f"matrices/{est}/{key}/t{t:03}_{mode}_{camera}_{slot}.csv"
                        grid = np.loadtxt(safe_child(folder, path), delimiter=",")
                        check(grid.shape == (4, 4) and
                              np.max(abs(grid.ravel() - blocks[bank][offset:offset + 16])) < THRESHOLD,
                              "matrix layout " + path)
                        for i, v in enumerate(grid.ravel()):
                            row, col = divmod(i, 4)
                            job = "|".join(meta[m]["job_id"] for m in (("NF", "V") if mode == "diff" else (mode,)))
                            expected[path, str(row), str(col)] = dict(
                                job_id=job, paired=int(paired), archive_key=key, request_t=t, estimate=est,
                                mode=mode, bank=bank, camera=camera, slot=slot, token=offset + i, value=v)
    check({f.relative_to(folder).as_posix() for f in (folder / "matrices").rglob("*.csv")} ==
          {path for path, _, _ in expected}, "untracked matrix")
    return validate_table(folder / "cells.csv", ("matrix", "row", "col"), expected)


def verify_tables(folder, tables, summaries, records, gates):
    checked = {}
    for est, (points, moves) in tables.items():
        d = folder if est == "main" else folder / est
        for name, items, time in (("requests", points, "request_t"), ("changes", moves, "end_t")):
            data = {(row["archive_key"], str(row[time])): row for row in items}
            checked[est + "_" + name] = validate_table(d / (name + ".csv"), ("archive_key", time), data)
        source_rows = {(p["archive_key"],): {"source_mode": p["source_mode"]} for p in points}
        for p in points:
            source_rows[p["archive_key"],]["E" + str(p["request_t"])] = p["source_E"]
        for m in moves:
            row = source_rows[m["archive_key"],]
            row[f"E{m['end_t']}_minus_E48"] = m["source_E"]
            row["paired" + str(m["end_t"])] = m["paired"]
        checked[est + "_source"] = validate_table(d / "source_only.csv", ("archive_key",), source_rows)
    indices = ("estimate", "phase", "end_t", "scope", "scene", "train_seed", "source_mode", "metric", "population")
    checked["summary_rows"] = validate_table(folder / "summary.csv", indices, summaries)
    checked["cells"] = verify_matrices(folder, records)
    checked["gates"] = validate_table(folder / "gates.csv", ("archive_key", "request_t", "mode", "call"), gates)
    return checked
