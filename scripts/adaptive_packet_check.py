"""Recheck the flat CASR Adaptive development packet using only Python and NumPy.

The four plans are pinned to the coordinator's frozen digests. Weight identity
is checked via receipt hashes. Include reset_differences.csv for pose matching.
Without it, strict subsets must be empty or complete within each seed.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

FROZEN = {
    "protocol.json": "6268ba40dd8d7c7f91b49be8d6d877818b3f1796096016a1ae72c47790d26a30",
    "train_plan.csv": "9330c9553f4dad5f1b2444d7c3d3b6da0c1fe4350e372031e11425c5dd5f02a0",
    "rollout_plan.csv": "1fc39619a9e2d00035ea19e08761bf7b963bbffbc5345473dd5b686c270d0642",
    "scenes.json": "dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3",
}
MODEL = "task mode seed"
SEEDS = ("0", "1", "2")
PRIMARY = ("T2", "Full-DPX", "success")
EVENTS = ("rejection", "reexploration", "repeated", "new_motion_after_read")
TIMINGS = ("issued_before_first_touch", "no_confirmed_contact", "vision_only_after_touch",
           "unknown_tactile_arrival", "issued_before_readable_touch", "issued_with_readable_touch",
           "no_clear_selection")
ERRORS = (("joint_rmse_mrad", "joint_sse_rad2", "joint_n", 1000, 7),
          ("gripper_rmse", "gripper_sse", "gripper_n", 1, 1))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, name):
    path = root / name
    require(not path.is_symlink(), f"indirect file {name}")
    data = path.read_bytes()
    if name in FROZEN:
        require(hashlib.sha256(data).hexdigest() == FROZEN[name], f"changed frozen file {name}")
    return data.decode("utf-8")


def table(root, name, keys):
    reader = csv.DictReader(io.StringIO(read(root, name + ".csv")), strict=True)
    header = reader.fieldnames or []
    require(set(keys.split()) <= set(header) and len(header) == len(set(header)) and
            "" not in header and "_at" not in header, f"{name}.csv header")
    rows = {}
    for row in reader:
        row["_at"] = f"{name}.csv line {reader.line_num}"
        require(None not in row and None not in row.values(), row["_at"] + " width")
        key = tuple(row[k] for k in keys.split())
        require(all(key) and key not in rows, f"{row['_at']} empty or duplicate key {key}")
        rows[key] = row
    return rows


def check_keys(found, wanted, name, partial=False):
    extra, missing = set(found) - set(wanted), set(wanted) - set(found)
    require(not extra and (partial or not missing),
            f"{name} keys {len(found)}/{len(wanted)}, extra {sorted(extra)[:1]}, missing {sorted(missing)[:1]}")


def equal(raw, expected):
    if isinstance(expected, list):
        data = json.loads(raw)
        return (isinstance(data, list) and len(data) == len(expected) and
                all(x is None if y is None else type(x) in (int, float) and equal(str(x), y)
                    for x, y in zip(data, expected)))
    if isinstance(expected, (float, np.floating)):
        return bool(raw) and math.isfinite(expected) and math.isclose(
            float(raw), expected, rel_tol=1e-10, abs_tol=1e-11)
    return raw == ("" if expected is None else str(expected))


def expect(row, **values):
    for k, v in values.items():
        if k not in row or not equal(row[k], v):
            raise ValueError(f"{row.get('_at', 'row')} {k} expected {v!r}, got {row.get(k)!r}")


def nonnegative(row, name):
    x = float(row[name])
    require(math.isfinite(x) and x >= 0, f"{row.get('_at')} invalid {name}")
    return x


def verify_errors(row, windows):
    require(windows > 0, "empty validation set")
    if row.get("j1_rmse_mrad"):
        axes = [nonnegative(row, f"j{j}_rmse_mrad") for j in range(1, 8)]
        expect(row, joint_rmse_mrad=math.hypot(*axes)/math.sqrt(7))
    for metric, sse, count, scale, dims in ERRORS:
        n = windows * 4 * 16 * dims
        expect(row, **{count: n, metric: scale * math.sqrt(nonnegative(row, sse) / n)})


def verify_training(models, plan, protocol, registry, partial):
    check_keys(models, plan, "training", partial)
    shared = {}
    demo_counts = {"recog07": 10, "univtac_grasp_classify": 2, "gauze": 21}
    for key, row in models.items():
        task, _, seed = key
        # UniVTAC validation windows and task-specific demo counts come from the split audit.
        n, v = protocol["train_windows"][task]
        expect(row, config_hash=plan[key]["config_hash"], steps=8000, windows=8000 * 128,
               train=n, val=v or 65, demos=demo_counts.get(task, 22))
        verify_errors(row, int(row["val"]))
        if task == "recog07":
            expect(row, split_sha256=registry["split_sha256"])
        if plan[key]["queue"] != "F1" and not partial:
            expect(row, deployment_receipt=True)
        for field in ("cache_sha256", "split_sha256", "ids_sha256", "target_sha256", "sensor_sha256",
                      "stats_sha256", "streams"):
            group = (task, field, seed if field == "streams" else "all")
            expect(row, **{field: shared.setdefault(group, row[field])})
        require(re.fullmatch("[0-9a-f]{40}", row["git"]), f"{key} training revision")
        for field in ("checkpoint_sha256", "receipt_sha256", "split_sha256", "ids_sha256",
                      "target_sha256", "sensor_sha256", "cache_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", row[field]), f"{key} {field}")
    for field in ("checkpoint_sha256", "receipt_sha256"):
        require(len({r[field] for r in models.values()}) == len(models), "reused " + field)


def verify_coverage(root, train, rollout, models, episodes):
    counts = table(root, "coverage", "kind queue")
    for kind, plan, rows in (("train", train, models), ("rollout", rollout, episodes)):
        for queue, planned in Counter(p["queue"] for p in plan.values()).items():
            row = counts.pop((kind, queue))
            group = [e for k, e in rows.items() if plan[k]["queue"] == queue]
            valid, pending = len(group), int(row["partial"])
            expect(row, planned=planned, valid=valid, unfinished=planned-valid, invalid=0,
                   missing=planned-valid-pending, native_success=sum(e.get("success") == "True" for e in group),
                   native_failure=sum(e.get("success") == "False" for e in group),
                   control_receipts=valid if kind == "rollout" else 0)
            require(0 <= pending <= planned-valid and valid <= int(row["completion_receipts"]) <=
                    int(row["executed_evidence"]) <= valid+pending, f"{kind} {queue} inconsistent coverage")
    require(not counts, "extra coverage rows")


@lru_cache(None)
def resample(n):
    return np.random.default_rng(20261229).integers(n, size=(10000, n))


def verify_fr3(root, offline):
    demos = table(root, "fr3_demo", MODEL + " episode")
    summary = table(root, "fr3_summary", MODEL)
    paired = table(root, "fr3_paired", "task contrast metric")
    layouts, groups = {}, defaultdict(dict)
    for key, row in demos.items():
        episode = int(key[-1])
        expect(row, draws=4, episode=episode)
        verify_errors(row, int(row["windows"]))
        groups[key[:-1]][episode] = row
    check_keys(groups, offline, "fr3_demo")
    arrays = {}
    for key, rows in groups.items():
        layout = {i: int(r["windows"]) for i, r in rows.items()}
        require(layout == layouts.setdefault(key[0], layout), f"FR3 demonstrations differ {key}")
        expect(offline[key], demos=len(rows), val=sum(layout.values()))
        # Rows are independent demonstrations. Columns keep SSE and element counts.
        arrays[key] = np.array([[float(rows[i][k]) for _, s, n, *_ in ERRORS for k in (s, n)]
                                for i in sorted(rows)])
        if "j1_rmse_mrad" in offline[key]:
            weights = list(layout.values())
            for j in range(1, 8):
                axis = f"j{j}_rmse_mrad"
                mse = np.average([nonnegative(r, axis)**2 for r in rows.values()], weights=weights)
                expect(offline[key], **{axis: math.sqrt(mse)})
    modes = {(t, m) for t, m, _ in groups}
    for task, mode in sorted(modes):
        seeds = [s for s in SEEDS if (task, mode, s) in arrays]
        for seed in seeds + ["all"]:
            keys = [(task, mode, s) for s in (seeds if seed == "all" else [seed])]
            data = sum(arrays[k] for k in keys)
            report = summary.pop((task, mode, seed))
            expect(report, demos=len(data), seeds=len(keys), seed_windows=int(data[:, 3].sum()) // 64)
            for j, (metric, sse, count, scale, _) in enumerate(ERRORS):
                a, n = data[:, 2*j:2*j+2].T
                totals = {sse: a.sum(), count: int(n.sum()), metric: scale * math.sqrt(a.sum()/n.sum())}
                if seed != "all":
                    expect(offline[keys[0]], **totals)
                errors = scale * np.sqrt(a/n)
                expect(report, **totals, **{metric+"_equal_demo_mean": errors.mean(),
                                           metric+"_demo_p50": np.median(errors),
                                           metric+"_demo_p95": np.percentile(errors, 95)})
        common = [s for s in seeds if (task, "Full", s) in arrays]
        if mode == "Full" or not common:
            continue
        left, right = (sum(arrays[task, m, s] for s in common) for m in ("Full", mode))
        ix = resample(len(left))
        for j, (metric, _, _, scale, _) in enumerate(ERRORS):
            a, n = left[:, 2*j:2*j+2].T
            b = right[:, 2*j]
            # Within a sampled demo, both arms have the same fixed seeds and counts.
            def delta(index):
                return scale * (np.sqrt(a[index].sum(-1)) - np.sqrt(b[index].sum(-1))) / np.sqrt(n[index].sum(-1))

            lo, hi = np.percentile(delta(ix), [2.5, 97.5]) if len(a) > 1 else (None, None)
            expect(paired.pop((task, "Full-"+mode, metric)), seeds=list(map(int, common)), demos=len(a),
                   improved_demos=int(sum(a < b)), tied_demos=int(sum(a == b)), worse_demos=int(sum(a > b)),
                   delta=delta(slice(None)), ci95_low=lo, ci95_high=hi)
    require(not summary and not paired, "extra FR3 summary or contrast")
    return len(demos)


def verify_tac(e, scene, success, steps):
    failures = {"environment termination", "policy time limit"}
    if steps == 552:
        failures.add("552-step evaluation limit")
    require(e["reason"] in ({"shared task success monitor"} if success else failures), e["_at"] + " reason")
    targets = {"cap_horizontal": 1, "cap_crosshatch": 0, "cap_smooth": 0, "unknown": -1, "none": None}
    target = targets[e["selection"]]
    lift = bool(e["target_lift_i"])
    if lift:
        require(0 <= int(e["target_lift_i"]) <= steps, e["_at"] + " target_lift_i")
    # Official success is unconditional. Placement is eligible only after a proxy lift.
    placed = int(success and steps >= int(e["target_lift_i"])+2) if lift else None
    sel, tick = e["selection_request_t"], e["first_touch_tick"]
    fusion = e["first_read_request_t"] if e["mode"] != "V" else ""
    after = int(int(sel) >= int(fusion)) if sel and fusion else None
    timing = ("no_clear_selection" if not sel else "no_confirmed_contact" if not tick else
              "issued_before_first_touch" if 5*int(sel) < int(tick) else
              "vision_only_after_touch" if e["mode"] == "V" else "unknown_tactile_arrival" if not fusion else
              "issued_with_readable_touch" if after else "issued_before_readable_touch")
    early = int(target == 1 and timing == "issued_before_first_touch") if tick and sel else None
    expect(e, target_slot=scene["target_slot"], permutation=scene["permutation"], duplicate_of=scene["duplicate_of"],
           first_probe_target=targets[e["first_probe"]], selection_target=target, no_clear_selection=int(not sel),
           correct_lift=int(lift), placement_den=int(lift), placement=placed,
           correct_lift_without_success=int(lift and not success), continuous=int(int(e["discontinuities"]) == 0),
           selection_timing=timing, first_fusion_read_t=fusion, selection_after_read=after,
           target_given_read=target if after else None, early_target=early)
    require(bool(sel) == (target in (0, 1)), e["_at"] + " selection")
    for name in EVENTS:
        num, den, unknown, excluded = (int(e[name+"_"+k]) for k in ("num", "den", "unknown", "ineligible"))
        require(0 <= num <= den and min(unknown, excluded) >= 0 and den+unknown+excluded == int(e["probes"]),
                e["_at"] + " " + name + " denominator")


def verify_uni(e, success, steps):
    rough = e["scene"] in ("8800", "8801", "8803")
    goal = "orange" if rough else "green"
    require(e["first_pad"] in ("none", "orange", "green"), e["_at"] + " first pad")
    failures = {"early_stop", "step_limit"} if steps == 300 else {"early_stop"}
    require(e["reason"] in ({"success"} if success else failures), e["_at"] + " reason")
    second = continuous = None
    if steps >= 16:
        second = (nonnegative(e, "rewrite8_mrad") <= 20 and nonnegative(e, "jump8_mrad") <= 25
                  and nonnegative(e, "block2_mae_mrad") <= 1)
        alarm = (nonnegative(e, "max_rewrite_mrad") > 50 or nonnegative(e, "max_jump_mrad") > 50
                 or nonnegative(e, "peak_step_mae_mrad") > 5)
        continuous = second and not alarm and nonnegative(e, "all_mae_mrad") <= 1.1
    expect(e, choice="rough" if rough else "plain", goal=goal,
           first_correct=e["first_pad"] == goal, wrong_then_success=success and e["first_pad"] not in (goal, "none"),
           strict_second=second, strict_all=continuous, joint=continuous and success)


def verify_episodes(episodes, rollout, models, scenes, partial):
    check_keys(episodes, rollout, "episodes", partial)
    revisions = {}
    blocks = defaultdict(dict)
    for key, e in episodes.items():
        queue, scene, seed, mode = key
        job = rollout[key]
        parent = job["task"], mode, seed
        model = models[parent]
        expect(model, config_hash=job["train_hash"], deployment_receipt=True)
        steps = int(e["steps"])
        stride, limit = (8, 300) if queue == "U1" else (4, 552)
        require(0 < steps <= limit and e["success"] in ("True", "False"), e["_at"] + " verdict")
        # Worker revisions can differ from training revisions. Each deployed model is fixed.
        require(re.fullmatch("[0-9a-f]{40}", e["revision"]), e["_at"] + " revision")
        expect(e, task=job["task"], config_hash=job["config_hash"], checkpoint_sha256=model["checkpoint_sha256"],
               deployment_receipt=True, revision=revisions.setdefault(parent, e["revision"]),
               frames=steps+1, requests=math.ceil(steps/stride))
        success = e["success"] == "True"
        if queue == "U1":
            verify_uni(e, success, steps)
        else:
            expect(e, split_sha256=model["split_sha256"])
            verify_tac(e, scenes[scene], success, steps)
        blocks[queue, scene, seed][mode] = e
    for field in ("receipt_sha256", "score_sha256"):
        digests = {e[field] for e in episodes.values()}
        require(len(digests) == len(episodes) and all(re.fullmatch("[0-9a-f]{64}", d) for d in digests),
                "invalid or reused " + field)
    return blocks


def value(e, field):
    return {"": None, "-1": -1, "False": 0, "True": 1, "0": 0, "1": 1}[e[field]]


def rate(report, name, rows, field=None):
    counts = Counter(value(e, field or name) for e in rows)
    den = counts[0] + counts[1]
    score = counts[1] / den if den else None
    expect(report, **{name+"_num": counts[1], name+"_den": den, name+"_rate": score,
                      name+"_ineligible": counts[None], name+"_unknown": counts[-1]})
    return score


def verify_summary(root, episodes, rollout):
    reports = table(root, "summary", "queue mode seed")
    sizes = Counter((q, m, s) for q, _, seed, m in rollout for s in (seed, "all"))
    check_keys(reports, sizes, "summary")
    groups = defaultdict(list)
    for (q, _, seed, m), e in episodes.items():
        groups[q, m, seed].append(e)
        groups[q, m, "all"].append(e)
    for key, report in reports.items():
        rows = groups[key]
        expect(report, planned=sizes[key], n=len(rows), scenes=len({e["scene"] for e in rows}))
        rate(report, "success", rows)
        medians = ["finger_mae_mm"]
        if key[0] == "U1":
            for field in ("strict_second", "strict_all", "joint", "first_correct"):
                rate(report, field, rows)
            for field in ("success", "first_correct"):
                scores = [rate(report, c+"_"+field, [e for e in rows if e["choice"] == c], field)
                          for c in ("rough", "plain")]
                expect(report, **{"balanced_"+field: None if None in scores else sum(scores)/2})
            medians += ["rewrite8_mrad", "jump8_mrad", "block2_mae_mrad", "all_mae_mrad"]
        else:
            for field in ("first_probe_target", "selection_target", "no_clear_selection", "correct_lift",
                          "placement", "correct_lift_without_success", "selection_after_read",
                          "early_target", "target_given_read", "continuous"):
                rate(report, field, rows)
            for name in EVENTS:
                counts = {name+"_"+s: sum(int(e[name+"_"+s]) for e in rows)
                          for s in ("num", "den", "ineligible", "unknown")}
                den = counts[name+"_den"]
                counts[name+"_rate"] = counts[name+"_num"]/den if den else None
                expect(report, **counts)
            for i in range(3):
                rate(report, f"slot{i}_success", [e for e in rows if e["target_slot"] == str(i)], "success")
            timing = Counter(e["selection_timing"] for e in rows)
            expect(report, contacts=sum(int(e["probes"]) for e in rows), **{k+"_n": timing[k] for k in TIMINGS})
            visible = [e for e in rows if e["visibility"] == "remote_annotations"]
            hist = {k: sum(int(e[k]) for e in visible) for k in
                    ("history_before_n", "history_eligible", "history_positive", "history_unknown")}
            den = hist["history_eligible"]
            expect(report, **hist, visibility_measured=len(visible),
                   visibility_no_selection=sum(e["visibility"] == "no_clear_selection" for e in rows),
                   visibility_insufficient=sum(e["visibility"] == "insufficient_evidence" for e in rows),
                   history_opportunity_rate=hist["history_positive"]/den if den else None)
            rate(report, "history_at_selection", visible)
            medians.append("arm_mae_mrad")
        for name in medians:
            xs = [nonnegative(e, name) for e in rows if e[name]]
            expect(report, **{name+"_n": len(xs), name+"_median": np.median(xs) if xs else None})
    return len(reports)


def verify_resets(root, blocks):
    if not (root / "reset_differences.csv").exists():
        return None
    rows = table(root, "reset_differences", "queue scene seed a b")
    same = set()
    uni = "joints_arm_mrad joints_finger_mm item_mm item_quat orange_mm orange_quat green_mm green_quat"
    tac = "joints_arm_mrad joints_finger_mm objects_mm objects_quat destination_mm destination_quat"
    tac_fields = [p+"_"+k for p in ("reset", "initial") for k in tac.split()]
    for key, modes in blocks.items():
        fields = uni.split() if key[0] == "U1" else tac_fields
        for a, b in combinations(sorted(modes), 2):
            k = key + (a, b)
            row = rows.pop(k)
            # Quaternion signs have already been aligned in these difference columns.
            match = max(nonnegative(row, f) for f in fields) == 0
            expect(row, matches_reset=match, matched_plans=min(int(modes[m]["requests"]) for m in (a, b)))
            if match:
                same.add(k)
    require(not rows, "extra reset comparisons")
    return same


def paired_stats(cells, arms):
    """Pair first, then give each scene a single vote regardless of its seed count."""
    by_scene = defaultdict(list)
    for (scene, seed), values in cells.items():
        delta = values[0] - values[1]
        if len(arms) == 4:
            delta -= values[2] - values[3]
        by_scene[scene].append(delta)
    diffs = [d for ds in by_scene.values() for d in ds]
    clusters = [100*sum(ds)/len(ds) for _, ds in sorted(by_scene.items())]
    n = len(clusters)
    lo = hi = None
    if n >= 2:
        samples = np.asarray(clusters)[resample(n)].mean(axis=1)
        lo, hi = np.percentile(samples, [2.5, 97.5])
    out = dict(pairs=len(cells), clusters=n, delta_pp=sum(clusters)/n if n else None,
               pooled_delta_pp=100*sum(diffs)/len(diffs) if diffs else None, ci95_low_pp=lo, ci95_high_pp=hi)
    for prefix, values in (("", diffs), ("cluster_", clusters)):
        out[prefix+"wins"] = sum(x > 0 for x in values)
        out[prefix+"ties"] = values.count(0)
        out[prefix+"losses"] = sum(x < 0 for x in values)
    for i, mode in enumerate(arms):
        out[mode+"_num"] = sum(v[i] for v in cells.values())
    return out


def verify_paired(root, blocks, rollout, protocol, same):
    reports = table(root, "paired", "queue contrast metric subset seed")
    total, primary = len(reports), {}
    for queue in ("T1", "T2", "U1"):
        modes = {m for q, _, _, m in rollout if q == queue}
        scenes = {i for q, i, _, _ in rollout if q == queue}
        metrics = ("first_correct", "strict_all") if queue == "U1" else (
            "correct_lift", "correct_lift_without_success", "continuous")
        for contrast in ["Full-DPX", *protocol["secondary"]]:
            arms = re.findall("[A-Za-z]+", contrast)
            if not set(arms) <= modes:
                continue
            matched = {(int(i), s): group for (q, i, s), group in blocks.items()
                       if q == queue and set(arms) <= group.keys()}
            if same is None:
                # Only empty and whole per-seed subsets are recoverable without a pose table.
                strict = set()
                for seed in SEEDS:
                    keys = {k for k in matched if k[1] == seed}
                    n = int(reports[queue, contrast, "success", "strict", seed]["pairs"])
                    require(n in (0, len(keys)), "mixed strict subset needs reset_differences.csv")
                    if n:
                        strict.update(keys)
            else:
                strict = {(i, s) for i, s in matched if all((queue, str(i), s, a, b) in same
                          for a, b in combinations(sorted(arms), 2))}
            for metric in ("success", *metrics):
                tag = (queue, contrast, metric)
                eligible = {k: [value(g[m], metric) for m in arms] for k, g in matched.items()}
                eligible = {k: v for k, v in eligible.items() if None not in v and -1 not in v}
                for subset in ("all", "strict"):
                    shifts = []
                    for seed in (*SEEDS, "all"):
                        report = reports.pop((*tag, subset, seed))
                        pool = {k: v for k, v in eligible.items() if seed == "all" or k[1] == seed}
                        cells = {k: v for k, v in pool.items() if subset == "all" or k in strict}
                        stats = paired_stats(cells, arms)
                        planned = len(scenes) * (3 if seed == "all" else 1)
                        expect(report, primary=tag == PRIMARY, planned=planned, excluded_reset=len(pool)-len(cells),
                               unmatched_or_ineligible=planned-len(pool), **stats)
                        if seed == "all":
                            available = [x for x in shifts if x is not None]
                            expect(report, seeds=len(available), seed_deltas_pp=shifts,
                                   seed_sd_pp=np.std(available, ddof=1) if len(available) > 1 else None,
                                   seed_range_pp=np.ptp(available) if len(available) > 1 else None)
                            if tag == PRIMARY:
                                primary[subset] = stats
                        else:
                            expect(report, seeds=None, seed_deltas_pp=None, seed_sd_pp=None, seed_range_pp=None)
                            shifts.append(stats["delta_pp"])
    require(not reports, "extra paired rows")
    return total, primary


def check_packet(root, allow_partial=False):
    if (root / "frozen.json").exists():
        require(json.loads(read(root, "frozen.json")) == FROZEN, "changed frozen manifest")
    protocol = json.loads(read(root, "protocol.json"))
    registry = json.loads(read(root, "scenes.json"))
    scenes = {str(r["scene"]): r for r in registry["scenes"]}
    train = table(root, "train_plan", "task mode train_seed")
    rollout = table(root, "rollout_plan", "queue scene_id train_seed mode")
    models = table(root, "training", MODEL)
    episodes = table(root, "episodes", "queue scene seed mode")
    verify_training(models, train, protocol, registry, allow_partial)
    blocks = verify_episodes(episodes, rollout, models, scenes, allow_partial)
    verify_coverage(root, train, rollout, models, episodes)
    summaries = verify_summary(root, episodes, rollout)
    same = verify_resets(root, blocks)
    pairs, primary = verify_paired(root, blocks, rollout, protocol, same)
    demos = verify_fr3(root, {k: r for k, r in models.items() if train[k]["queue"] == "F1"})
    complete = len(models) == len(train) and len(episodes) == len(rollout)
    failures = sum(e["success"] == "False" for e in episodes.values())
    return dict(ok=True, run_id=protocol["run_id"], complete=complete, training=len(models),
                episodes=len(episodes), failures=failures, summary_rows=summaries, paired_rows=pairs,
                fr3_demo_rows=demos, reset_differences_checked=same is not None,
                primary=protocol["primary"], results=primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="allow missing receipts on the frozen grid")
    args = parser.parse_args()
    try:
        print(json.dumps(check_packet(args.data, args.allow_partial), allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, csv.Error, ArithmeticError) as exc:
        parser.error(f"invalid packet ({exc})")
