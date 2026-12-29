"""Validate the safe evidence schema before writing any public artifact."""
import math
import re

from .common import (
    BENCHMARK, HISTORICAL, KEYS, METRICS, MODELS, NAMES, OLD, TASK, encoded, group, hex_id, index, match, parent,
    require, sha, suffix, write_csv,
)
from .latex import check_width, render
from .native import END, LIMIT, SUCCESS, TIMEOUT
from .reference import check_old
from .statistics import POSE, paired, totals
from .training import check_training, readout

MODEL_FIELDS = (
    "task mode seed parent_mode steps batch params git inference_git weight_evidence checkpoint_sha256 "
    "receipt_sha256 manifest_sha256 deploy_receipt_sha256 config_hash protocol_sha256 source_sha256 "
    "cache_sha256 split_sha256 sensor_sha256 init_sha256 order_sha256 order_digest noise_digest tau_digest "
    "stats_cm stats_cs stats_ym stats_ys"
).split()
TRIAL_FIELDS = (
    "task mode seed scene queue correct_lift success target_lift_i steps reason lift_source attempt requests "
    "checkpoint_sha256 revision rollout_config_sha256 benchmark_sha256 upstream_git receipt_sha256 "
    "results_sha256 score_sha256 scorer_sha256 trajectory_sha256 reset_sha256 layout_sha256 goals_sha256 "
    "frames_sha256 plans_sha256 requests_sha256 first_noise_sha256 first_cameras_sha256 first_rgb_sha256 "
    "reset_xy_sha256 reset_linf_m renderer_git renderer_code_sha256 dispatch_order"
).split() + list(POSE)
VIDEO_FIELDS = "video_status video_sha256 frames fps width height codec".split()
ANCHORS = {"V": (48, 38), "NF": (33, 28)}


def validate(data):
    require(set(data) - {"unavailable"} == {"schema", "run_id", "models", "episodes"}
            and type(data["schema"]) is int and data["schema"] == 1
            and re.fullmatch(r"table3_[0-9]{8}_[0-9]{6}", data["run_id"]), "wrong evidence format")
    models = index(data["models"], ("mode", "seed"))
    episodes = index(data["episodes"], ("mode", "seed", "scene"))
    require(models.keys() <= set(MODELS) and episodes.keys() <= set(KEYS), "outside Table 3")
    for key, entry in index(data.get("unavailable", []), ("mode", "seed", "scene")).items():
        require(set(entry) == {"mode", "seed", "scene", "reason"} and type(entry["seed"]) is int,
                "unknown gap fields")
        if key[2] is None:
            require(key[:2] in MODELS and key[:2] not in models and entry["reason"] == "manifest_not_local",
                    "inconsistent missing model")
        else:
            require(type(key[2]) is int and key in KEYS and key not in episodes and entry["reason"] in
                    ("results_not_local", "unidentified_checkpoint"), "inconsistent missing terminal")
    # No arbitrary source strings, host IDs or absolute paths are copied into the public package.
    for row in [*models.values(), *episodes.values()]:
        require(row["task"] == TASK and type(row["seed"]) is int, "bad task/seed")
        for k, v in row.items():
            if k.endswith(("_sha256", "_digest")) or k.startswith("stats_") or k == "config_hash":
                if k != "receipt_sha256" or v is not None:
                    hex_id(v)
            if k.endswith("git") or k == "revision":
                hex_id(v, 40)
    optional_deploy = {"inference_git", "deploy_receipt_sha256"}
    for (mode, _), row in models.items():
        require(set(row) in (set(MODEL_FIELDS), set(MODEL_FIELDS) - optional_deploy)
                and row["receipt_sha256"] is not None
                and row["weight_evidence"] in ("receipt", "local_file"), "unknown training fields")
        match(row, parent_mode=parent(mode), steps=8000, batch=128,
              params=23203977 if parent(mode) == "V" else 24124170)
    check_training(models)
    for key, row in episodes.items():
        mode, seed, scene = key
        require(set(row) <= set(TRIAL_FIELDS + VIDEO_FIELDS) and (mode, seed) in models,
                "unknown terminal fields or model")
        require({"results_sha256", "revision", "receipt_sha256"} <= row.keys(), "terminal provenance")
        model = models[mode, seed]
        match(row, queue=group(scene), checkpoint_sha256=model["checkpoint_sha256"])
        if "inference_git" in model:
            match(row, revision=model["inference_git"])
        if row["receipt_sha256"] is not None:
            match(row, benchmark_sha256=BENCHMARK)
            require({"attempt", "rollout_config_sha256", "upstream_git"} <= row.keys(), "receipt provenance")
        if "dispatch_order" in row:
            require(mode not in OLD and type(row["dispatch_order"]) is int and row["dispatch_order"] >= 0
                    and {"renderer_git", "renderer_code_sha256"} <= row.keys(), "dispatch provenance")
        require(type(scene) is int and type(row["steps"]) is int and 1 <= row["steps"] <= 552
                and type(row["success"]) is int and row["reason"] in (SUCCESS, END, TIMEOUT, LIMIT)
                and row["success"] == int(row["reason"] == SUCCESS), f"bad verdict {key}")
        if row["reason"] == LIMIT:
            match(row, steps=552)
        if "requests" in row:
            require({"requests_sha256", "plans_sha256", "first_noise_sha256"} <= row.keys(), "request evidence")
            match(row, requests=(row["steps"] + 3) // 4)
        if "reset_sha256" in row:
            require(set(POSE) | {"layout_sha256"} <= row.keys(), "reset evidence")
        if "reset_linf_m" in row:
            require(type(row["reset_linf_m"]) is float and math.isfinite(row["reset_linf_m"])
                    and row["reset_linf_m"] >= 0, "reset distance")
        evidence = [k for k in ("trajectory", "score") if k + "_sha256" in row]
        match(row, lift_source="+".join(evidence) or "unknown")
        lift = row["target_lift_i"]
        require(lift is None or type(lift) is int and 1 <= lift <= row["steps"] - 2, "invalid lift state")
        if not evidence:
            require(lift is None, "unsupported lift time")
        match(row, correct_lift=int(lift is not None) if evidence else None)
        require(row["video_status"] in ("decoded", "mismatch", "missing", "decode_error"), "video evidence")
        if row["video_status"] == "decoded":
            require(set(VIDEO_FIELDS) <= row.keys(), "incomplete decode evidence")
            match(row, frames=row["steps"] + 1, fps="20")
        if "fps" in row or "codec" in row:
            require(row["codec"] in ("h264", "hevc", "mpeg4", "av1") and
                    re.fullmatch(r"[0-9]+(/[0-9]+)?", row["fps"]), "bad video metadata")
        for field in ("requests", "attempt", "height", "width", "frames"):
            if field in row:
                require(type(row[field]) is int and row[field] > 0, f"invalid {field}")
    for field in ("receipt_sha256", "results_sha256", "dispatch_order"):
        ids = [v[field] for v in episodes.values() if v.get(field) is not None]
        require(len(ids) == len(set(ids)), f"duplicate terminal {field}")
    for scene in {k[-1] for k in episodes}:
        present = [r for r in episodes.values() if r["scene"] == scene and r.get("first_noise_sha256")]
        require(len({r["first_noise_sha256"] for r in present}) <= 1, "unpaired first noise")
    references = check_old(models, episodes)
    for mode, expected in ANCHORS.items():
        row = totals(episodes, mode)
        require(row["terminals"] == 60 and tuple(row[k + "_num"] for k in METRICS) == expected,
                f"historical anchor mismatch {mode}")
    return models, episodes, references


def build(data, out, *, latex=False):
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "output must be empty")
    models, episodes, references = validate(data)
    out.mkdir(parents=True, exist_ok=True)
    table = [totals(episodes, m) for m in NAMES]
    tex = render(table)
    if latex:
        for width in (234, 240, 252):
            check_width(tex, width)
    effects, mismatch = paired(episodes)
    issues, trial_rows, model_rows, videos = [], [], [], []
    gaps = index(data.get("unavailable", []), ("mode", "seed", "scene"))

    def issue(mode, seed, scene, category, detail, action):
        issues.append(dict(task=TASK, mode=mode, seed=seed, scene=scene, category=category,
                           detail=detail, treatment=action))

    def source(mode):
        return HISTORICAL if mode in OLD else data["run_id"]

    for mode, seed in MODELS:
        row = models.get((mode, seed))
        record = dict(task=TASK, mode=mode, seed=seed, parent_mode=parent(mode), source=source(mode),
                      status="reused" if mode in OLD else "completed" if row else "missing")
        routes = readout(mode)
        record.update({k: routes[k] for k in ("read_second", "tactile", "injection", "direct", "instant")})
        if row:
            record.update(row)
            if row["weight_evidence"] == "receipt":
                issue(mode, seed, None, "weight", "receipt_only", "no_local_weight_claim")
            if "deploy_receipt_sha256" not in row:
                issue(mode, seed, None, "deployment", "receipt_not_local", "scores_retained")
        else:
            reason = gaps.get((mode, seed, None), {}).get("reason", "training_receipt_not_local")
            issue(mode, seed, None, "model", reason, "missing")
        model_rows.append(record)
    for mode, seed, scene in KEYS:
        key = mode, seed, scene
        row = episodes.get(key, {})
        base = dict(task=TASK, mode=mode, seed=seed, scene=scene, queue=group(scene), source=source(mode))
        trial = dict(base, status="reused" if mode in OLD else "completed" if row else "missing")
        trial.update({k: v for k, v in row.items() if k in TRIAL_FIELDS})
        trial_rows.append(trial)
        video = dict(base, video_status="no_terminal",
                     relative_path=f"{source(mode)}/media/{suffix(*key)}/video.mp4")
        video.update({k: v for k, v in row.items() if k in VIDEO_FIELDS})
        videos.append(video)
        if not row:
            reason = gaps.get(key, {}).get("reason", "no_local_terminal_evidence")
            issue(*key, "terminal", reason, "missing")
            continue
        reference = episodes[parent(mode), seed, scene]
        if row.get("layout_sha256") != reference.get("layout_sha256"):
            issue(*key, "layout", "nominal_layout_mismatch_or_unavailable", "scores_retained")
        if row.get("reset_linf_m", 0) > 1e-4:
            issue(*key, "layout", "reset_xy_over_0.1_mm", "scores_retained")
        if not row["success"]:
            issue(*key, "official_failure", row["reason"], "included")
        if row["lift_source"] != "trajectory+score":
            issue(*key, "lift", row["lift_source"], "unknown" if row["correct_lift"] is None else "included")
        if row["video_status"] != "decoded":
            issue(*key, "video", row["video_status"], "scores_retained")
        for field in ("receipt_sha256", "requests_sha256", "plans_sha256", "reset_sha256", "frames_sha256"):
            if not row.get(field):
                issue(*key, "archive", "missing_" + field, "scores_retained")
    for contrast, seed, scene, reason in mismatch:
        issue(contrast, seed, scene, "strict_pair", reason, "all_retained_strict_excluded")

    (out / "evidence.json").write_bytes(encoded(data))
    write_csv(out / "models.csv", model_rows, ["source", "status", *MODEL_FIELDS,
                                              "read_second", "tactile", "injection", "direct", "instant"])
    write_csv(out / "per_episode.csv", trial_rows, ["source", "status", *TRIAL_FIELDS])
    write_csv(out / "video_index.csv", videos,
              ["source", "task", "mode", "seed", "scene", "queue", "relative_path", *VIDEO_FIELDS])
    write_csv(out / "per_seed.csv", (totals(episodes, m, s) for m, s in MODELS))
    write_csv(out / "table3.csv", table)
    write_csv(out / "paired_effects.csv", effects)
    write_csv(out / "exceptions.csv", issues, ["task", "mode", "seed", "scene", "category", "detail", "treatment"])
    (out / "table3.tex").write_text(tex, encoding="utf-8")
    decoded = sum(r["video_status"] == "decoded" for r in videos)
    audit = dict(planned_models=len(MODELS), planned_episodes=len(KEYS),
                 models=len(models), terminals=len(episodes), new_models=len(models)-6,
                 deployment_receipts=sum("deploy_receipt_sha256" in m for m in models.values()),
                 new_terminals=len(episodes)-120, reused_models=6, reused_terminals=120,
                 terminal_receipts=sum(bool(v.get("receipt_sha256")) for v in episodes.values()),
                 trajectory_and_score=sum(v["lift_source"] == "trajectory+score" for v in episodes.values()),
                 correct_lift_coverage=sum(v["correct_lift"] is not None for v in episodes.values()),
                 decoded=decoded, decoded_frames=sum(r["frames"] for r in videos if r["video_status"] == "decoded"),
                 verified_plans=sum(v.get("requests", 0) for v in episodes.values()),
                 strict_pair_exceptions=len(mismatch),
                 indices_sha256=effects[0]["indices_sha256"], historical_sources=references)
    (out / "audit.json").write_bytes(encoded(audit))
    lines = [f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir())]
    (out / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return audit
