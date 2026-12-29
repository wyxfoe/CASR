"""Normalize sealed receipts without accepting aliased policy families or new episode keys."""

import json
import re
from pathlib import PurePosixPath

from .common import (ALL, HISTORY, NA, NEW, NF, PAPER, QUEUE, T, U, dp_noise, expect,
                     flag, identity, index, material, read, require, sha)
from .history import episodes, historical, layouts
from .common import ADAPT

EXTRAS = ("terminal_recomputed", "stage", "diagnostic", "goal", "target_lift_i", "initial_pose_sha256",
          "frames", "requests", "requests_checked", "noise_requests", "noise_sha256", "sensor_evidence",
          "decoded_frames", "native_video_sha256", "native_decoded_frames", "ready_sha256", "summary_sha256")
PAPER_TO_ID = {v: k for k, v in PAPER.items()}
MISSING = ("", NA, None)
TIMEOUTS = {"step_limit", "policy time limit", "552-step evaluation limit"}
SUCCESS = {T: "shared task success monitor", U: "success"}
REASONS = {T: {"environment termination", "policy time limit", "552-step evaluation limit"},
           U: {"early_stop", "step_limit"}}


def integer(value):
    require(isinstance(value, (int, str)) and str(value).isdecimal() and str(int(value)) == str(value),
            "expected a non-negative decimal integer")
    return int(value)


def field(row, *names, default=None):
    values = [row[n] for n in names if row.get(n) not in MISSING]
    require(len(set(map(str, values))) <= 1, f"conflicting aliases {names}")
    if not values:
        require(default is not None, f"missing {names[0]}")
        return default
    return values[0]


def binary(row, *names, default=None):
    values = {flag(row[n]) for n in names if row.get(n) not in MISSING}
    require(len(values) <= 1 and (values or default is not None), f"expected consistent {names}")
    return values.pop() if values else default


def key(row, model=False):
    method = row["method"]
    method = PAPER_TO_ID.get(method, method)
    k = (row["task"], method, integer(field(row, "seed", "train_seed")))
    if model:
        require(k in {a[:3] for a in ALL}, f"unknown model {k}")
        return k
    k += (integer(field(row, "scene", "scene_id")),)
    require(k in ALL, f"out-of-scope key {k}")
    return k


def records(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as src:
            return [json.loads(line) for line in src]
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    return read(path)


def episode_status(success, reason):
    return "valid_success" if success else "valid_timeout" if reason in TIMEOUTS else "valid_failure"


def terminal(task, success, reason, steps):
    require((reason == SUCCESS[task] if success else reason in REASONS[task]),
            f"unknown or conflicting official termination {reason!r}")
    limit = 300 if task == U else 552
    require(0 < steps <= limit and (reason not in {"step_limit", "552-step evaluation limit"}
                                  or steps == limit), "invalid terminal time")


def public_video(value):
    if value in MISSING:
        return NA
    path = PurePosixPath(value)
    require(path.as_posix() == value and not path.is_absolute() and ".." not in path.parts
            and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_./-]*\.mp4", value), "unsafe video index")
    return value


def maybe_sha(r, name):
    return NA if r.get(name) in MISSING else sha(r[name])


def supplement(row, book, geometry):
    k = key(row)
    require(k in NEW, f"not a permitted supplement {k}")
    task, method, seed, scene = k
    q = QUEUE[scene]
    require(field(row, "queue", "group", default=q) == q and row.get("book", book) == book
            and integer(field(row, "scene_seed", "env_seed", default=scene)) == scene,
            f"scene metadata {k}")
    if "mode" in row:
        expect(row, mode=method)
    require(binary(row, "official_valid", default=1) == 1, f"no valid official result {k}")
    success = binary(row, "success", "official_success", "native_success")
    reason = field(row, "reason", "termination")
    n = integer(row["steps"])
    terminal(task, success, reason, n)
    stride = 8 if task == U else 4
    for name, target in (("frames", n+1), ("requests", (n+stride-1)//stride),
                         ("prefix_start", int(method == "diffusion")), ("prefix_length", stride)):
        if row.get(name) not in MISSING:
            require(integer(row[name]) == target, f"{name} mismatch {k}")
    if row.get("status") not in MISSING:
        require(row["status"] == episode_status(success, reason), "terminal status")
    noise = NA
    if method == "diffusion" and not (row.get("noise_seed0") in MISSING and
                                      binary(row, "archive_ok", "archive_complete", default=NA) == 0):
        noise = integer(field(row, "noise_seed0"))
        require(noise == dp_noise(task, scene) and row.get("native_task", U if task == U else "recog/07")
                == (U if task == U else "recog/07"), f"native diffusion noise mismatch {k}")
    slot = order = lift = choice = NA
    if task == T:
        slot = field(row, "target_slot", default=NA)
        order = field(row, "permutation", default=NA)
        if slot != NA:
            require(str(slot) == geometry[scene]["target_slot"], f"target slot {k}")
        if order != NA:
            require(str(order) == geometry[scene]["permutation"], f"layout {k}")
        lift = binary(row, "correct_lift", default=NA)
        if lift != NA and row.get("target_lift_i") not in MISSING:
            require(lift and 0 < integer(row["target_lift_i"]) <= n, "contradictory lift record")
        require(row.get("choice") in MISSING, "unexpected material for Recog")
    else:
        choice = field(row, "choice", "material", default=NA)
        require(choice in (NA, material(scene)), f"material mismatch {k}")
        require(row.get("goal") in (*MISSING, "orange" if material(scene) == "rough" else "green"),
                f"wrong pad {k}")
        require(row.get("correct_lift") in MISSING, "unexpected lift for U1")
    decoded = binary(row, "video_decodable", default=NA)
    if row.get("decoded_frames") not in MISSING:
        count_ok = int(integer(row["decoded_frames"]) == n + 1)
        require(decoded != 1 or count_ok, "video decode count mismatch")
        decoded = count_ok if decoded == NA else decoded
    video = public_video(row.get("video"))
    video_sha = maybe_sha(row, "video_sha256")
    require(decoded != 1 or video_sha != NA, "decoded video with no digest")
    return dict(**identity(k), source="supplement", source_id=book, model_version="four_policy_vt",
                checkpoint_sha256=sha(field(row, "checkpoint_sha256", "weight_sha256")),
                trajectory_sha256=maybe_sha(row, "trajectory_sha256"), score_sha256=maybe_sha(row, "score_sha256"),
                receipt_sha256=sha(row["receipt_sha256"]), reset_sha256=maybe_sha(row, "reset_sha256"),
                native_sha256=maybe_sha(row, "native_sha256"), success=success, reason=reason, steps=n,
                correct_lift=lift, target_slot=slot, permutation=order, choice=choice, noise_seed0=noise,
                video=video, video_sha256=video_sha, video_decodable=decoded,
                archive_ok=binary(row, "archive_ok", "archive_complete", default=NA),
                media_evidence="decoded" if decoded == 1 else "decode_failed" if decoded == 0 else "unverified",
                limitation=NA if decoded == 1 and video != NA else "video_evidence_gap")


def weights(rows):
    weights_by_key = {}
    for row in rows:
        k = key(row, model=True)
        if k in weights_by_key:
            require(weights_by_key[k] == row["checkpoint_sha256"], f"checkpoint changed within {k}")
        weights_by_key[k] = sha(row["checkpoint_sha256"])
    require(len(set(weights_by_key.values())) == len(weights_by_key), "checkpoint reused across training keys")
    return weights_by_key


def manifest_check(rows, manifest):
    actual = weights(rows)
    declared = index(manifest, lambda r: key(r, model=True))
    for k, row in declared.items():
        if row.get("checkpoint_sha256") in MISSING and k not in actual:
            continue
        sha(row["checkpoint_sha256"])
        for field_name, expected in (("steps", 8000), ("batch", 128), ("horizon", 16)):
            if field_name in row:
                require(integer(row[field_name]) == expected, "training protocol mismatch")
    for k, value in actual.items():
        if k not in declared:
            require(k not in {a[:3] for a in NEW}, f"missing manifest for new model {k}")
        else:
            require(declared[k]["checkpoint_sha256"] == value, f"wrong manifest weight {k}")


def combine(root, new, manifest=None):
    rows = historical(root)
    ledger = episodes(root / NF / "tables/job_ledger.csv", "policy")
    geometry = layouts(root / ADAPT / "data")
    extras = index(new, key)
    require(extras.keys() <= NEW, "only the 80 eligible VT supplements may enter")
    for k in sorted(extras):
        rows.append(supplement(extras[k], ledger[k]["book"], geometry))
    combined = index(rows, key)
    require(HISTORY <= combined.keys() <= ALL, "episode coverage")
    index(rows, lambda r: r["source_id"])
    index(rows, lambda r: r["receipt_sha256"])
    index((r for r in rows if r["trajectory_sha256"] != NA), lambda r: r["trajectory_sha256"])
    weights(rows)
    if manifest is not None:
        manifest_check(rows, manifest)
    return rows


def public(row):
    task, method, seed, scene = key(row)
    result = dict(task=task, method=PAPER[method], train_seed=seed, scene_id=scene,
                  queue=row["queue"], book=row["source_id"], scene_seed=scene,
                  source="prior" if row["source"] == "history" else "supplement",
                  status=episode_status(row["success"], row["reason"]))
    for name in ("success", "reason", "steps", "model_version", "checkpoint_sha256", "receipt_sha256",
                 "native_sha256", "score_sha256", "trajectory_sha256", "reset_sha256", "noise_seed0",
                 "correct_lift", "target_slot", "permutation", "choice", "archive_ok", "video",
                 "video_sha256", "video_decodable", "media_evidence", "limitation"):
        result[name] = row.get(name, NA)
    if "terminal_recomputed" in row:
        result.update({f: row.get(f, NA) for f in EXTRAS})
    return result
