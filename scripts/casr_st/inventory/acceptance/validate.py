"""Validate the public record before recomputing it, including links to frozen historical keys."""
from itertools import product
import math

from scripts.paper_nf.F.native import CAPS

from .. import sealed
from ..identity import CURRENT, NATIVE_STATS, NEW, OLD, PARAMS, digest, require
from .common import (FIT_PIN, REGISTRIES, RUN, SCENE, SEEDS, TABLE, hex_id, keyed, match, model_spec, route,
                     train_hash)
from .events import TIMES, stage
from .native import LIMIT, SUCCESS, TERMINATED, TIMEOUT, scorer
from .statistics import EVENTS

MODEL_FIELDS = """task mode seed parent_mode visual_sampling spatial_rule steps batch params windows
git config_hash cache_sha256 split_sha256 sensor_sha256 protocol_sha256 init_sha256 source_sha256
manifest_sha256 receipt_sha256 checkpoint_sha256 order_sha256 weight_evidence resume_sha256
validation_ids_sha256 validation_target_sha256 order_digest noise_digest tau_digest stats_cm stats_cs
stats_ym stats_ys inference_git deploy_receipt_sha256 arm_max_mrad grip_max preflight_sha256
acceptance_sha256""".split()

EPISODE_FIELDS = """task mode seed parent_mode visual_sampling spatial_rule scene queue success steps
reason requests stage geometry_i released_i stable_i target_lift_i correct_lift correct_lift_without_success
placement layout_sha256 reset_linf_m target_slot initial_joints_sha256 initial_objects_sha256
initial_destination_sha256 reset_joints_sha256 reset_objects_sha256 reset_destination_sha256 first_cameras_sha256
receipt_sha256 checkpoint_sha256 revision rollout_config_sha256 attempt benchmark_sha256 renderer_git
renderer_sha256 first_noise_sha256 first_rgb_sha256 score_sha256 scorer_sha256 score_status trajectory_sha256
reset_sha256 goals_sha256 frames_sha256 plans_sha256 requests_sha256 results_sha256 events_sha256
final_sha256 raw_sha256 video_sha256 video_status decoded_frames collection_sha256 archive_sha256
archive_bytes mirrors member_count raw_local archive_status""".split()

EVENT_FIELDS = """probes ambiguous_probes first_probe first_probe_target selection selection_target
selection_source selection_t selection_request_t first_touch_tick first_read_request_t first_fusion_read_t
tactile_path first_rejection_confirm_i first_rejection_request_t first_next_motion_t first_next_motion_request_t
selection_after_read no_clear_selection continuous discontinuities first_jump_t arm_mae_mrad""".split()
EVENT_FIELDS += [f"{name}_{k}" for name in EVENTS for k in ("num", "den", "unknown", "ineligible")]

FIT_GAPS = ("fit_in_progress", "no_training_receipt", "weight_not_local", "no_deployment_receipt",
            "incomplete_fit_transfer")
TRIAL_GAPS = ("terminal_not_local", "no_native_terminal", "terminal_without_verified_fit",
              "unsealed_native_result", "missing_final_acknowledgment", "incomplete_terminal_transfer")


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def number(x, hi=math.inf):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= hi


def hashes(row, nullable):
    for k, v in row.items():
        if k in nullable and v is None:
            continue
        if k.endswith(("_sha256", "_digest")) or k == "config_hash" or k.startswith("stats_"):
            hex_id(v)
        if k in ("revision", "git", "inference_git", "renderer_git"):
            hex_id(v, 40)


def model(row, prior, registries):
    m, s = row["mode"], row["seed"]
    parent = model_spec(m)["parent_mode"]
    shared = prior[parent, str(s)]
    require(set(row) == set(MODEL_FIELDS), "model schema")
    match(row, **route(m, s), params=PARAMS[parent], steps=8000, batch=128, windows=1024000,
          **{k: shared[k] for k in ("split_sha256", "sensor_sha256", "init_sha256", "order_sha256",
                                   "order_digest", "noise_digest", "tau_digest")},
          **{"stats_"+k: v for k, v in NATIVE_STATS.items()})
    require(number(row["arm_max_mrad"], 5) and number(row["grip_max"], .05), "deployment bounds")
    require(row["weight_evidence"] in ("local_file", "sealed_reference"), "weight evidence")
    hashes(row, ("preflight_sha256", "acceptance_sha256") if m in OLD else ())
    if m in OLD:
        match(row, git=shared["train_revision"], inference_git=shared["inference_revision"],
              source_sha256=shared["source_digest"], deploy_receipt_sha256=shared["deployment_sha256"],
              resume_sha256=shared["resume_recorded_sha256"], preflight_sha256=None, acceptance_sha256=None,
              **{k: shared[k] for k in ("config_hash", "cache_sha256", "protocol_sha256",
                                        "checkpoint_sha256", "receipt_sha256")})
    else:
        reg = registries[TABLE if m in CURRENT else RUN]
        bank = reg["short_sha256"] if row["visual_sampling"] == "short" else shared["cache_sha256"]
        match(row, git=reg["training_revision"], inference_git=reg["training_revision"],
              config_hash=train_hash(m, s), protocol_sha256=reg["protocol_sha256"],
              cache_sha256=bank, weight_evidence="local_file")


def event_check(row):
    n = row["steps"]
    for k in EVENT_FIELDS:
        v = row[k]
        if k in ("first_probe", "selection"):
            require(v in (*CAPS, "unknown", "none"), "unknown cap")
            expected = None if v == "none" else -1 if v == "unknown" else int(v == CAPS[1])
            match(row, **{k+"_target": expected})
        elif k == "selection_source":
            require(v in (None, "closed_pull", "loaded_root15", "closed_pull+loaded_root15"), "choice source")
        elif k == "arm_mae_mrad":
            require(number(v), "tracking error")
        elif k.endswith(("_t", "_i", "_tick")):
            limit = 5*n if k.endswith("_tick") else n if k.endswith("_i") else n-1
            require(v is None or integer(v, 0, limit), "outside control clock")
            if k.endswith("_request_t"):
                require(v is None or v % 4 == 0, "not a request")
        elif not k.endswith("_target") and k != "selection_after_read":
            require(integer(v, 0, 15*n), "invalid stage count")
    for k in EVENTS:
        num, den, unknown, excluded = [row[f"{k}_{s}"] for s in ("num", "den", "unknown", "ineligible")]
        require(num <= den and den+unknown+excluded == row["probes"], "event denominator")
    t = row["selection_t"]
    issue = None if t is None else t//4*4
    arrival = row["first_read_request_t"] if row["parent_mode"] != "V" else None
    require((t is None) == (row["selection"] in ("none", "unknown")) == (row["selection_source"] is None)
            and row["ambiguous_probes"] <= row["probes"], "selection")
    match(row, no_clear_selection=int(t is None), selection_request_t=issue,
          tactile_path=int(row["parent_mode"] != "V"), first_fusion_read_t=arrival,
          selection_after_read=None if issue is None or arrival is None else int(issue >= arrival),
          continuous=int(row["discontinuities"] == 0))


def terminal_check(row):
    n, ok, reason = row["steps"], row["success"], row["reason"]
    require(integer(n, 1, 552) and integer(ok, 0, 1) and reason in (SUCCESS, TERMINATED, TIMEOUT, LIMIT)
            and (reason != LIMIT or n == 552) and ok == int(reason == SUCCESS), "invalid terminal")
    lift = row["target_lift_i"]
    require(all(row[k] is None or integer(row[k], 1, n) for k in TIMES)
            and (lift is None or lift+2 <= n), "event outside trajectory")
    require(row["released_i"] is None or row["geometry_i"] is not None
            and row["geometry_i"] <= row["released_i"], "release before geometry")
    require(not ok or row["released_i"] is not None, "success without release")
    match(row, requests=(n+3)//4, stable_i=n if ok else None, correct_lift=int(lift is not None),
          correct_lift_without_success=int(lift is not None and not ok),
          placement=ok if lift is not None else None, stage=stage(row))


def media_check(row):
    old = row["mode"] in OLD
    score, movie, archive = row["score_status"], row["video_status"], row["archive_status"]
    require(score in ("verified", "missing") and movie in ("decoded", "missing"), "media status")
    require(integer(row["raw_local"], 0, 4) and integer(row["member_count"], 15, 16), "native member count")
    optional = {"final_sha256", "renderer_git"} if old else set()
    if score == "verified":
        match(row, scorer_sha256=scorer(row["mode"]))
        event_check(row)
    else:
        match(row, score_sha256=None, scorer_sha256=None)
        optional.update(("score_sha256", "scorer_sha256"))
    if movie == "decoded":
        match(row, decoded_frames=row["steps"]+1)
    else:
        match(row, video_sha256=None, decoded_frames=None)
        optional.add("video_sha256")
    if archive == "pending":
        require(not old, "historical archive missing")
        match(row, collection_sha256=None, archive_sha256=None, mirrors=None, archive_bytes=None)
        optional.update(("collection_sha256", "archive_sha256"))
    else:
        require(archive in ("local_verified", "legacy_vault" if old else "mirrored")
                and score == "verified" and movie == "decoded" and integer(row["archive_bytes"], 1, 2**63-1),
                "incomplete archive")
        match(row, mirrors=None if old else 2)
    hashes(row, optional)


def episode(row, model_row, prior):
    mode, seed, scene = row["mode"], row["seed"], row["scene"]
    fields = EPISODE_FIELDS + (EVENT_FIELDS if row["score_status"] == "verified" else [])
    require(set(row) == set(fields) and integer(row["attempt"], 1, 2**31) and integer(row["target_slot"], 0, 2)
            and number(row["reset_linf_m"]), "episode schema or geometry")
    match(row, **route(mode, seed, scene), checkpoint_sha256=model_row["checkpoint_sha256"],
          revision=model_row["inference_git"])
    if mode in OLD:
        ref = prior[mode, str(seed), str(scene)]
        match(row, attempt=1, final_sha256=None, renderer_git=None, rollout_config_sha256=ref["config_hash"],
              target_lift_i=int(ref["target_lift_i"]) if ref["target_lift_i"] else None,
              **{k: int(ref[k]) for k in ("steps", "success", "correct_lift", "archive_bytes")},
              **{k: ref[k] for k in ("reason", "receipt_sha256", "score_sha256", "video_sha256",
                                     "trajectory_sha256", "reset_sha256", "archive_sha256")})
    else:
        match(row, rollout_config_sha256=digest([model_row["config_hash"], scene]))
    terminal_check(row)
    media_check(row)


def validate(data):
    require(set(data) == {"schema", "run_id", "registries", "models", "episodes", "gaps"}, "evidence schema")
    match(data, schema=1, run_id=RUN)
    regs = data["registries"]
    require(isinstance(regs, dict) and regs.items() <= REGISTRIES.items(), "unrecognized frozen evidence")
    models = keyed(data["models"], ("mode", "seed"))
    trials = keyed(data["episodes"], ("mode", "seed", "scene"))
    gaps = keyed(data["gaps"], ("mode", "seed", "scene"))
    prior, archive, _ = sealed.build()
    for modes in (OLD, CURRENT):
        active = modes == OLD or TABLE in regs
        expected = set(product(modes, SEEDS)) if active else set()
        require({k for k in models if k[0] in modes} == expected and
                {k for k in trials if k[0] in modes} == {(*k, i) for k in expected for i in SCENE},
                "incomplete or unsealed reference grid")
    for k, r in models.items():
        model(r, prior, regs)
    for k in ("checkpoint_sha256", "receipt_sha256", "config_hash", "deploy_receipt_sha256", "manifest_sha256"):
        keyed(models.values(), (k,))
    for k in ("validation_ids_sha256", "validation_target_sha256"):
        require(len({r[k] for r in models.values()}) == 1, "validation mismatch")
    for modes in (NEW, CURRENT):
        rows = [r for r in models.values() if r["mode"] in modes]
        for s in SEEDS:
            require(len({r["acceptance_sha256"] for r in rows if r["seed"] == s}) <= 1, "conflicting release")
        for key in ("preflight_sha256", "source_sha256"):
            require(len({r[key] for r in rows}) <= 1, "mixed training protocol")
    new = [models[k] for k in product(NEW, SEEDS) if k in models]
    if len(new) == 15:
        require(digest(new) == FIT_PIN, "models differ from the pinned endpoint audit")
    for (m, s, scene), row in trials.items():
        require((m, s) in models, "terminal without fit")
        episode(row, models[m, s], archive)
        ref = trials["V", 0, scene]
        match(row, **{k: ref[k] for k in ("layout_sha256", "target_slot", "benchmark_sha256", "first_noise_sha256")})
    for k in ("receipt_sha256", "rollout_config_sha256", "final_sha256", "score_sha256", "archive_sha256",
              "video_sha256", "collection_sha256"):
        keyed((r for r in trials.values() if r[k] is not None), (k,))
    for (m, s, scene), gap in gaps.items():
        route(m, s, scene)
        require(m in NEW and set(gap) == {"mode", "seed", "scene", "reason"}
                and gap["reason"] in (FIT_GAPS if scene is None else TRIAL_GAPS)
                and ((m, s) not in models if scene is None else (m, s, scene) not in trials), "invalid missing key")
    return models, trials, gaps
