"""CPU-only direction calibration on original demonstrations and archived Vision controls."""
from __future__ import annotations

import numpy as np

from campaign_shared_plan import read, sha
from s3_campaign_contract import CACHE, LABELS, PAD, SCENES, VISION, require
from s3_probe_inputs import audit
from s3_probe_stats import changes, direction
from uni_state_compare import check_independent, group_source, read_episode
from uni_state_conditions import train_prefixes
from uni_state_load import N_TRAIN, cache_rows
from univtac_data import TASK


def demonstrations(root):
    """Recover target side from the selected prism and verify the terminal pad pose."""
    meta = root / "cache" / TASK / "complete.json"
    require(sha(meta) == CACHE, "unrecognized split")
    spec = read(meta)["spec"]
    ids = cache_rows(root)["ids"][:N_TRAIN]
    demos = list(train_prefixes(root, ids))
    require(len(demos) == len({r["demo"] for r in demos}) == 16, "wrong demo count")
    for row in demos:
        row["direction_8"] = direction(row["observed_dj7_mrad"])
        row["choice_rng"] = str(np.random.default_rng(row["demo"]).choice(["rough", "plain"]))
        row["hdf5_sha256"] = spec["files"][f'episode_{row["demo"]:03d}']["sha256"]
        require(row["choice"] == row["choice_rng"] and PAD[row["choice"]] == row["goal"],
                "demonstration metadata and prism differ")
    summary = []
    for choice, expected in (("rough", (5, 162)), ("plain", (11, 353))):
        group = [r for r in demos if r["choice"] == choice]
        n = sum(r["origins"] for r in group)
        require((len(group), n) == expected, "wrong demonstration counts")
        q = [r["observed_dj7_mrad"] for r in group]
        x = [r["goal_projection_mm"] for r in group]
        summary.append(dict(choice=choice, goal=PAD[choice], demonstrations=len(group), windows=n,
                            min_dj7_mrad=min(q), max_dj7_mrad=max(q), min_projection_mm=min(x),
                            max_projection_mm=max(x), direction_matches=sum(
                                r["direction_8"] == r["goal"] for r in group),
                            positive_projections=sum(v > 0 for v in x)))
    return demos, summary


def vision_baseline(history, original):
    """Rebuild the previous five scored episodes, separate from all new offline plans."""
    src, schema, checkpoint, verified = group_source(original.parent, history.parent, "b_s3")
    require(schema == "S3" and checkpoint == VISION, "wrong Vision baseline")
    episodes, rows = [], []
    for s in SCENES:
        ep, _, _, _, positions, z = read_episode(src, "b_s3", schema, checkpoint, s)
        episodes.append(ep)
        require(np.random.default_rng(s).choice(["rough", "plain"]) == ep["choice"] == LABELS[s],
                "scene identity mismatch")
        arrivals = [(p["state"], ep["goal"] if p["success"] else
                     ("orange" if ep["goal"] == "green" else "green"))
                    for p in positions if p["success"] or p["other_pose"]]
        q0 = z["q"][0, :8]
        row = {k: ep[k] for k in ("scene", "choice", "goal", "success", "strict_all", "all_mae_mrad")}
        row["first_pad_state"], row["first_pad"] = arrivals[0] if arrivals else (None, "neither")
        for k in (8, 16):
            delta = changes(z["predicted"][0, k-1], q0)
            row.update({f"plan_d{axis}_{k}": v for axis, v in delta.items()})
            row[f"plan_direction_{k}"] = direction(delta["j7_mrad"])
        rows.append(row)
    check_independent(verified, episodes)
    counts = dict(successes=sum(r["success"] for r in rows),
                  rough_successes=sum(r["success"] for r in rows if r["choice"] == "rough"),
                  plain_successes=sum(r["success"] for r in rows if r["choice"] == "plain"),
                  first_green=sum(r["first_pad"] == "green" for r in rows),
                  strict=sum(r["strict_all"] for r in rows),
                  median_mae_mrad=float(np.median([r["all_mae_mrad"] for r in rows])))
    require(counts["successes"] == counts["plain_successes"] == 2 and counts["rough_successes"] == 0
            and counts["first_green"] == counts["strict"] == 5
            and round(counts["median_mae_mrad"], 3) == .229, "unexpected Vision reference")
    return rows, counts


def historical_tables(history, original):
    rows = audit(history, original)
    demos, d_summary = demonstrations(history.parent / "unidev01")
    original_plans, counts = vision_baseline(history, original)
    return dict(observations=list(rows.values()), demonstrations=demos, demo_summary=d_summary,
                historical_vision=original_plans), counts
