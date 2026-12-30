"""Input validation for the matched Recog 07 experiment. No model dependencies."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path


POLICY = {"V": "Vision", "D": "Direct", "NF": "CASR"}
PARAMETERS = {"V": 23203977, "D": 24190218, "NF": 24124170}
CONTEXT = {"": "Long", "_SPAVG": "Spatial Average", "_SHORT": "Short", "_CUR": "Current"}
MODES = tuple(p + suffix for p in POLICY for suffix in CONTEXT)
ADDED = ("D_SHORT", "D_CUR")
HISTORICAL = tuple(m for m in MODES if m not in ADDED)
SCENES = (*range(9000, 9005), *range(9100, 9115))
SEEDS = (0, 1, 2)
METRICS = ("correct_lift", "success")
EVENTS = ("rejection", "reexploration", "repeated")
POSE = tuple(f"{x}_{k}_sha256" for x in ("reset", "initial") for k in ("joints", "objects", "destination"))
BANK = {
    "long": "9d56c76fe47561df98f6d7191a0d6ad7599e9efa4bbef39c75dc72d3fe34a5bc",
    "short": "0196220ad68d81dcd8db22391ba11c5ec2b9305d7878f93d44ce779e5ca6fe06",
}
REASONS = {
    "shared task success monitor": "valid_success",
    "policy time limit": "valid_timeout",
    "552-step evaluation limit": "valid_timeout",
    "environment termination": "valid_failure",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return bool(re.fullmatch(r"[0-9a-f]{64}", value or ""))


def fresh(path):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    require(not any(path.iterdir()), f"Output must be empty: {path}")
    return path


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        records = csv.DictReader(f)
        fields = records.fieldnames
        require(fields and len(fields) == len(set(fields)), f"Bad CSV header in {path}")
        for r in records:
            require(None not in r and None not in r.values(), f"Ragged CSV in {path}")
            yield r


def write(path, rows):
    rows = list(rows)
    require(rows, f"No rows to write for {path}")
    fields = list(rows[0])
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            require(r.keys() == rows[0].keys(), f"Mismatched columns for {path}")
            writer.writerow({k: "N/A" if v is None else v for k, v in r.items()})


def save_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def meta(mode):
    parent = mode.split("_")[0]
    return dict(mode=mode, policy=POLICY[parent], context=CONTEXT[mode[len(parent):]])


def variant(r):
    mode = r["mode"]
    parent = mode.split("_")[0]
    expected = {"task": "recog07", "parent_mode": parent,
                "spatial_rule": "avg" if mode.endswith("_SPAVG") else "intact",
                "visual_sampling": {"Short": "short", "Current": "current"}.get(meta(mode)["context"], "long")}
    require(all(r[k] == v for k, v in expected.items()), f"Incorrect frozen protocol for {mode}")


def indexed(rows, modes, *, models=False):
    keys = {(m, s) for m in modes for s in SEEDS}
    if not models:
        keys = {(*k, c) for k in keys for c in SCENES}
    out = {}
    for r in rows:
        key = r["mode"], int(r["seed"])
        if not models:
            key += int(r["scene"]),
        require(key in keys and key not in out, f"Unexpected or duplicate key {key}")
        out[key] = r
    require(keys == out.keys(), f"Missing {len(keys - out.keys())} keys, e.g. {sorted(keys - out.keys())[:3]}")
    return out


def validate_models(path, modes):
    """Match the endpoint, deployment contract and random streams to the same-seed parent."""
    models = indexed(read(path), modes, models=True)
    for k in ("checkpoint_sha256", "receipt_sha256", "deploy_receipt_sha256"):
        require(len({m[k] for m in models.values()}) == len(models), f"Repeated {k} across endpoints")
    for (m, s), r in models.items():
        variant(r)
        fields = [k for k in r if k.endswith(("_sha256", "_digest")) or k.startswith("stats_") or k == "config_hash"]
        require(all(digest(r[f]) for f in fields), f"Invalid endpoint digest {m}/{s}")
        require(int(r["steps"]) == 8000 and int(r["batch"]) == 128
                and int(r["params"]) == PARAMETERS[r["parent_mode"]], f"Capacity or budget mismatch {m}/{s}")
        require(0 <= float(r["arm_max_mrad"]) <= 5 and 0 <= float(r["grip_max"]) <= .05,
                f"Unqualified deployment {m}/{s}")
        require(r["cache_sha256"] == BANK["short" if m.endswith("_SHORT") else "long"],
                f"Feature bank changed {m}/{s}")
        for f in ("init_sha256", "split_sha256", "order_sha256", "sensor_sha256", "order_digest",
                  "noise_digest", "tau_digest", "stats_cm", "stats_cs", "stats_ym", "stats_ys"):
            require(r[f] == models[r["parent_mode"], s][f], f"{f} differs from parent {m}/{s}")
    return models


def verify_episode(r):
    variant(r)
    tag = f"{r['mode']}/{r['seed']}/{r['scene']}"
    require(r["queue"] == ("T1" if int(r["scene"]) < 9100 else "T2"), f"Unexpected queue {tag}")
    require(r["reason"] in REASONS and REASONS[r["reason"]] == r["status"],
            f"Not a verified official terminal {tag}")
    for name in (*POSE, "receipt_sha256", "score_sha256", "scorer_sha256", "checkpoint_sha256",
                 "trajectory_sha256", "plans_sha256", "requests_sha256", "goals_sha256",
                 "results_sha256", "rollout_config_sha256", "first_noise_sha256", "first_rgb_sha256"):
        require(digest(r[name]), f"Bad {name} for {tag}")
    n = int(r["steps"])
    require(1 <= n <= 552 and int(r["requests"]) == (n + 3) // 4, f"Clock mismatch {tag}")
    require(r["status"] != "valid_timeout" or n == 552, f"Early timeout {tag}")
    for name in (*METRICS, "no_clear_selection", "continuous", "tactile_path", "correct_lift_without_success"):
        require(r[name] in ("0", "1"), f"Invalid {name} {tag}")
    require(int(r["tactile_path"]) == int(r["parent_mode"] != "V"), f"Tactile routing {tag}")
    success, lift = int(r["success"]), int(r["correct_lift"])
    require(success == (r["status"] == "valid_success") == bool(r["stable_i"]), f"Success mismatch {tag}")
    require(not success or int(r["stable_i"]) == n, f"Terminal clock {tag}")
    require(lift == bool(r["target_lift_i"]) and (not lift or 1 <= int(r["target_lift_i"]) <= n - 2),
            f"Lift clock mismatch {tag}")
    # A recorded official verdict and measured lift are independent labels.
    require(int(r["correct_lift_without_success"]) == lift * (1-success)
            and r["placement"] == (r["success"] if lift else ""), f"Placement mismatch {tag}")
    require(r["selection_target"] in ("", "-1", "0", "1")
            and int(r["no_clear_selection"]) == (r["selection_target"] in ("", "-1")),
            f"Selection denominator mismatch {tag}")
    tracking = float(r["arm_mae_mrad"])
    require(math.isfinite(tracking) and tracking >= 0 and int(r["discontinuities"]) >= 0
            and int(r["continuous"]) == (int(r["discontinuities"]) == 0), f"Control metric {tag}")
    for name in EVENTS:
        num, den, unknown, skip = (int(r[f"{name}_{f}"]) for f in ("num", "den", "unknown", "ineligible"))
        require(0 <= num <= den and min(unknown, skip) >= 0 and den + unknown + skip == int(r["probes"]),
                f"Event counts inconsistent {name} {tag}")
    require(int(r["reexploration_den"]) + int(r["reexploration_unknown"]) == int(r["rejection_num"]),
            f"Re-exploration denominator changed {tag}")


def load_records(episodes, modes=MODES, models=None, renderers=None):
    data = indexed(read(episodes), modes)
    ledger = validate_models(models, modes) if models else None
    devices = indexed(read(renderers), modes) if renderers else {}
    receipts, endpoints, noise, slots = set(), {}, {}, {}
    for k, r in data.items():
        verify_episode(r)
        ck, scene = r["checkpoint_sha256"], k[2]
        require(r["receipt_sha256"] not in receipts, f"Receipt used twice {k}")
        receipts.add(r["receipt_sha256"])
        require(endpoints.setdefault(k[:2], ck) == ck, f"Checkpoint drift {k}")
        require(noise.setdefault(scene, r["first_noise_sha256"]) == r["first_noise_sha256"],
                f"Unpaired first noise {k}")
        require(slots.setdefault(scene, r["target_slot"]) == r["target_slot"], f"Layout mismatch {k}")
        if ledger:
            model = ledger[k[:2]]
            require(ck == model["checkpoint_sha256"] and r["revision"] == model["inference_git"],
                    f"Deployment drift {k}")
        if devices:
            device = devices[k]
            for name in ("receipt_sha256", "renderer"):
                if r.get(name) and device.get(name):
                    require(device[name] == r[name], f"Renderer provenance mismatch {k}")
            if device.get("evidence_sha256"):
                require(digest(device["evidence_sha256"]), f"Bad evidence hash {k}")
            r["renderer"] = device["renderer"]
        # Never deduce hardware from model or temporal context.
        if not r.get("renderer"):
            r["renderer"] = "unknown"
        require(re.fullmatch(r"[A-Za-z0-9_ +\-]{2,30}", r["renderer"]), f"Unsupported hardware label {k}")
    require(len(set(endpoints.values())) == len(endpoints), "Checkpoint reused under different identities")
    return data
