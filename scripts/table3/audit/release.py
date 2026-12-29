"""Validate the safe evidence schema before writing any public artifact."""
import re

from .common import (
    HISTORICAL, KEYS, METRICS, MODELS, NAMES, OLD, TASK, encoded, group, hex_id, index, match, parent,
    require, sha, suffix, write_csv,
)
from .latex import check_width, render
from .native import END, LIMIT, SUCCESS, TIMEOUT
from .reference import check_old
from .statistics import POSE, paired, totals
from .training import check_training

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
    "frames_sha256 plans_sha256 requests_sha256 first_noise_sha256 first_cameras_sha256 first_rgb_sha256"
).split() + list(POSE)
VIDEO_FIELDS = "video_status video_sha256 frames fps width height codec".split()
ANCHORS = {"V": (48, 38), "NF": (33, 28)}


def validate(data):
    require(set(data) == {"schema", "run_id", "models", "episodes"} and data["schema"] == 1
            and re.fullmatch(r"table3_[0-9]{8}_[0-9]{6}", data["run_id"]), "wrong evidence format")
    models = index(data["models"], ("mode", "seed"))
    episodes = index(data["episodes"], ("mode", "seed", "scene"))
    require(models.keys() <= set(MODELS) and episodes.keys() <= set(KEYS), "outside Table 3")
    # No arbitrary source strings, host IDs or absolute paths are copied into the public package.
    for row in [*models.values(), *episodes.values()]:
        require(row["task"] == TASK and type(row["seed"]) is int, "bad task/seed")
        for k, v in row.items():
            if k.endswith(("_sha256", "_digest")) or k.startswith("stats_") or k == "config_hash":
                if k != "receipt_sha256" or v is not None:
                    hex_id(v)
            if k.endswith("git") or k == "revision":
                hex_id(v, 40)
    for (mode, _), row in models.items():
        require(set(row) <= set(MODEL_FIELDS) and row["weight_evidence"] in ("receipt", "local_file"),
                "unknown training fields")
        match(row, parent_mode=parent(mode), steps=8000, batch=128,
              params=23203977 if parent(mode) == "V" else 24124170)
    check_training(models)
    for key, row in episodes.items():
        mode, seed, scene = key
        require(set(row) <= set(TRIAL_FIELDS + VIDEO_FIELDS) and (mode, seed) in models,
                "unknown terminal fields or model")
        model = models[mode, seed]
        match(row, queue=group(scene), checkpoint_sha256=model["checkpoint_sha256"])
        if "inference_git" in model:
            match(row, revision=model["inference_git"])
        require(type(scene) is int and type(row["steps"]) is int and 1 <= row["steps"] <= 552
                and type(row["success"]) is int and row["reason"] in (SUCCESS, END, TIMEOUT, LIMIT)
                and row["success"] == int(row["reason"] == SUCCESS), f"bad verdict {key}")
        require(row["lift_source"] in ("unknown", "score", "trajectory", "trajectory+score"), "lift source")
        lift = row["target_lift_i"]
        require(lift is None or type(lift) is int and 1 <= lift <= row["steps"] - 2, "invalid lift state")
        match(row, correct_lift=None if row["lift_source"] == "unknown" else int(lift is not None))
        require(row["video_status"] in ("decoded", "mismatch", "missing", "decode_error"), "video evidence")
        if row["video_status"] == "decoded":
            match(row, frames=row["steps"] + 1, fps="20")
        if "codec" in row:
            require(row["codec"] in ("h264", "hevc", "mpeg4", "av1") and
                    re.fullmatch(r"[0-9]+(/[0-9]+)?", row["fps"]), "bad video metadata")
        for field in ("requests", "attempt", "height", "width", "frames"):
            if field in row:
                require(type(row[field]) is int and row[field] > 0, f"invalid {field}")
    for field in ("receipt_sha256", "results_sha256"):
        ids = [v[field] for v in episodes.values() if v.get(field)]
        require(len(ids) == len(set(ids)), f"duplicate terminal {field}")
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

    def issue(mode, seed, scene, category, detail, action):
        issues.append(dict(task=TASK, mode=mode, seed=seed, scene=scene, category=category,
                           detail=detail, treatment=action))

    def source(mode):
        return HISTORICAL if mode in OLD else data["run_id"]

    for mode, seed in MODELS:
        row = models.get((mode, seed))
        record = dict(task=TASK, mode=mode, seed=seed, parent_mode=parent(mode), source=source(mode),
                      status="reused" if mode in OLD else "completed" if row else "missing")
        if row:
            record.update(row)
            if row["weight_evidence"] == "receipt":
                issue(mode, seed, None, "weight", "receipt_only", "no_local_weight_claim")
        else:
            issue(mode, seed, None, "model", "no_training_receipt", "missing")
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
            issue(*key, "terminal", "no_official_result", "missing")
            continue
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
    write_csv(out / "models.csv", model_rows, ["source", "status", *MODEL_FIELDS])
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
                 new_terminals=len(episodes)-120, reused_models=6, reused_terminals=120,
                 correct_lift_coverage=sum(v["correct_lift"] is not None for v in episodes.values()),
                 decoded=decoded, decoded_frames=sum(r["frames"] for r in videos if r["video_status"] == "decoded"),
                 indices_sha256=effects[0]["indices_sha256"], historical_sources=references)
    (out / "audit.json").write_bytes(encoded(audit))
    lines = [f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir())]
    (out / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return audit
