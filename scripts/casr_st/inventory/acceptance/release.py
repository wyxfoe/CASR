"""Deterministic public tables. The optional comparator has no role in producing them."""
from collections import Counter
import csv
import io

from ..identity import ADAPTIVE, CURRENT, NEW, OLD, TASK, require, sha
from .common import (ANALYSIS, BOOT_SEED, DRAWS, EPISODES, MODELS, POSE, RUN, SCENE,
                     TABLE, encoded, route, suffix, token)
from .events import timing
from .native import SUCCESS, TERMINATED
from .statistics import bootstrap, effects, source, summarize
from .validate import EPISODE_FIELDS, EVENT_FIELDS, MODEL_FIELDS, validate

DERIVED = ("source", "status", "selection_timing", "early_target", "target_given_read",
           "first_readable", "first_turn", "first_rejection", "clear_choice")
KEY = ("task", "source", "mode", "seed", "scene")
ISSUES = (*KEY, "reason")
VIDEO = (*KEY, "receipt_sha256", "score_status", "score_sha256", "video_status", "video_sha256",
         "video", "steps", "decoded_frames", "frames_sha256", "first_cameras_sha256")
ARCHIVE = (*KEY, "receipt_sha256", "collection_sha256", "archive_status", "archive", "archive_sha256",
           "archive_bytes", "mirrors", "member_count", "raw_local", "raw_sha256", "index_key")
LIFT_COLUMNS = ("contrast", "arms", "kind", "metric", "seed", "subset", "planned", "common_pairs",
                "strict_pairs", "status", "lift", "cell_n", "left_num", "right_num", "left_only", "right_only",
                "both", "neither", "wins", "ties", "losses", "pairs", "clusters", "delta_pp", "pooled_delta_pp",
                "ci95_low_pp", "ci95_high_pp", "valid_draws")


def derived(row):
    status = ("valid_success" if row["reason"] == SUCCESS else "valid_failure"
              if row["reason"] == TERMINATED else "valid_timeout")
    extra = dict(source=source(row["mode"]), status=status)
    if row["score_status"] == "verified":
        issued, tick = row["selection_request_t"], row["first_touch_tick"]
        label = timing(issued, tick, row["tactile_path"], row["first_fusion_read_t"])
        early = label == "issued_before_first_touch"
        after = row["selection_after_read"] == 1
        target = row["selection_target"]
        extra.update(selection_timing=label, early_target=target if issued is None else int(early and target == 1),
                     target_given_read=target if after else None, first_readable=int(row["first_read_request_t"] is not None),
                     first_turn=int(row["first_next_motion_t"] is not None),
                     first_rejection=int(row["first_rejection_confirm_i"] is not None),
                     clear_choice=1-row["no_clear_selection"])
    return dict(row, **extra)


def issues(models, trials, gaps):
    def missing(m, s, i, default):
        reason = gaps.get((m, s, i), {}).get("reason", default)
        return dict(task=TASK, source=source(m), mode=m, seed=s, scene=i,
                    reason="pending_table3" if m in CURRENT else reason)

    for m, s in MODELS:
        if (m, s) not in models:
            yield missing(m, s, None, "no_training_receipt")
        for i in SCENE:
            if (m, s, i) not in trials:
                yield missing(m, s, i, "no_native_terminal")
                continue
            row = trials[m, s, i]
            for tag, absent in (("score", "missing"), ("video", "missing"), ("archive", "pending")):
                if row[tag+"_status"] == absent:
                    yield missing(m, s, i, "missing_"+tag)


def indices(episodes):
    video, archive = [], []
    for r in episodes:
        m, s, i = r["mode"], r["seed"], r["scene"]
        root = ADAPTIVE if m in OLD else TABLE if m in CURRENT else RUN
        path = str(suffix(m, s, i))
        video.append(dict({k: r[k] for k in VIDEO if k in r}, video=f"{root}/media/{path}/video.mp4"))
        archive.append(dict({k: r[k] for k in ARCHIVE if k in r},
                            archive=f"{root}/evidence/{path}.tar.zst", index_key=token(m, s, i)))
    return video, archive


def counts(models, trials, modes):
    fits = [r for r in models if r["mode"] in modes]
    rows = [r for r in trials if r["mode"] in modes]
    return dict(models=len(fits), steps=sum(r["steps"] for r in fits),
                local_weights=sum(r["weight_evidence"] == "local_file" for r in fits),
                terminals=len(rows), successes=sum(r["success"] for r in rows),
                failures=sum(1-r["success"] for r in rows), correct_lifts=sum(r["correct_lift"] for r in rows),
                requests=sum(r["requests"] for r in rows), verified_scores=sum(bool(r["score_sha256"]) for r in rows),
                decoded_videos=sum(bool(r["video_sha256"]) for r in rows),
                decoded_frames=sum(r["decoded_frames"] or 0 for r in rows),
                archive_index=sum(bool(r["archive_sha256"]) for r in rows),
                local_archives=sum(r["archive_status"] == "local_verified" for r in rows),
                local_rgb_streams=sum(r["raw_local"] for r in rows),
                archive_bytes=sum(r["archive_bytes"] or 0 for r in rows),
                stages=dict(Counter(r["stage"] for r in rows)))


def exported_effects(rows):
    """Reserve wins, ties and losses for direct comparisons. Keep raw interaction signs in effects()."""
    return [dict(row, wins=None, ties=None, losses=None) if row["kind"] == "interaction" else row
            for row in rows]


def build(data):
    models, trials, gaps = validate(data)
    fits = [dict(models[k], source=source(k[0])) for k in MODELS if k in models]
    observed = {k: derived(trials[k]) for k in EPISODES if k in trials}
    rows = list(observed.values())
    rates, stages = summarize(observed)
    paired, keys, lifts = effects(observed)
    video, archive = indices(rows)
    missing = list(issues(models, trials, gaps))
    complete = not any(r["mode"] in NEW for r in missing)
    if complete:
        require(all((r["planned"], r["common_pairs"], r["valid_draws"]) == (60, 60, DRAWS)
                    for r in paired if r["seed"] == r["subset"] == "all" and "_CUR" not in r["arms"]),
                "coverage failure")
    comparisons = []
    for m, s, i in observed:
        r = observed[m, s, i]
        anchor = observed["V", 0, i]
        differences = [k for k in POSE if r[k] != anchor[k]]
        comparisons.append(dict(**route(m, s, i), strict_v_s0=int(not differences),
                                different_fields="|".join(differences), reset_linf_m=r["reset_linf_m"],
                                nominal_match=int(r["reset_linf_m"] <= .0001), layout_sha256=r["layout_sha256"],
                                cameras_match_v_s0=int(r["first_cameras_sha256"] == anchor["first_cameras_sha256"])))
    audit = dict(schema=1, run_id=RUN, complete=complete, registries=data["registries"],
                 planned_new=dict(models=15, steps=120000, terminals=300),
                 new=counts(fits, rows, NEW), historical=counts(fits, rows, OLD),
                 current=counts(fits, rows, CURRENT), current_status="verified" if TABLE in data["registries"]
                 else "pending_table3", exceptions=dict(Counter(r["reason"] for r in missing)),
                 different_from_v_seed0=sum(1-r["strict_v_s0"] for r in comparisons),
                 analysis_sha256=ANALYSIS, bootstrap=dict(seed=BOOT_SEED, draws=DRAWS, scenes=SCENE,
                 quantiles=[.025, .975], method="linear", indices_le_i64_sha256=bootstrap()[1]))
    tables = {"models": fits, "per_episode": rows, "per_seed": rates, "stage_metrics": stages,
              "paired_effects": exported_effects(paired), "paired_keys": keys, "paired_lifts": lifts,
              "initial_states": comparisons,
              "video_index": video, "archive_index": archive, "exceptions": missing}
    return audit, tables


def csv_bytes(rows, fields=None):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields or tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def render(data, audit, tables):
    fixed = dict(models=(*MODEL_FIELDS, "source"), per_episode=(*EPISODE_FIELDS, *EVENT_FIELDS, *DERIVED),
                 paired_lifts=LIFT_COLUMNS, exceptions=ISSUES, video_index=VIDEO, archive_index=ARCHIVE)
    outputs = {"audit.json": encoded(audit), "evidence.json": encoded(data)}
    for name, rows in tables.items():
        outputs[name+".csv"] = csv_bytes(rows, fixed.get(name))
    outputs["SHA256SUMS"] = "".join(f"{sha(b)}  {k}\n" for k, b in sorted(outputs.items())).encode()
    return outputs
