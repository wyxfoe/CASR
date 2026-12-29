"""Table 3 only. An allowed scene is never an assignment by itself."""
from __future__ import annotations

import hashlib
import os
import re

import adaptive_plan
from adaptive_tac_archive import IDENTITY, indices as native_indices
from adaptive_tac_scenes import SCENES, T1, TASK
from recog07_freeze_rollout_io import encoded
from tacmind_rollout import checksum, read, require

PARENTS = {"V_CUR": "V", "NF_CUR": "NF", "NF_SHARED": "NF", "NF_POST": "NF"}
CURRENT = ("V_CUR", "NF_CUR")
# Compact, sorted encoding of the original native development catalog.
SCENES_SHA256 = "dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3"
PROVENANCE = ("run_id", "config_hash", "train_hash", "protocol_sha256", "cache_sha256",
              "split_sha256", "train_revision", "parent_mode", "ablation_id")


def digest(value, size=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{size}}}", value) is not None


def identity(record, expected=None):
    mode, seed, scene = (record[k] for k in ("mode", "seed", "scene"))
    require(record["task"] == TASK and mode in PARENTS and type(seed) is int and seed in (0, 1, 2)
            and type(scene) is int and scene in SCENES, "outside Table 3 Recog 07")
    require(digest(record["checkpoint_sha256"]) and digest(record["revision"], 40),
            "invalid checkpoint or deployment revision")
    for k, v in (("scene_id", scene), ("scene_seed", scene), ("train_seed", seed),
                 ("group", "T1" if scene in T1 else "T2"), ("parent_mode", PARENTS[mode]),
                 ("ablation_id", mode)):
        require(k not in record or (type(record[k]) is type(v) and record[k] == v),
                "conflicting identity: " + k)
    if expected is not None:
        require(all(record[k] == expected[k] for k in IDENTITY), "worker or evidence identity mismatch")
    return {k: record[k] for k in IDENTITY}


def indices(t, mode):
    row = native_indices(t, PARENTS[mode])
    if mode in CURRENT:
        # The decoded packet has 17 identical views, the actual clip has 4.
        row.update(rgb_indices=[t]*17, history_source_indices=[t]*4)
    row.update(wire_rgb_indices=[t] if mode in CURRENT else row["rgb_indices"],
               wire_touch_indices=row["touch_indices"] if row["uses_touch"] else [])
    return row


def location(run, item):
    return run / "rollout" / TASK / f'{item["mode"]}_s{item["seed"]}' / str(item["scene"])


def output(run, job):
    identity(job)
    folder = location(run, job)
    require(run.is_absolute() and run.resolve(strict=True) == run and run.name == job["run_id"]
            and re.fullmatch(r"table3_[0-9]{8}_[0-9]{6}", run.name)
            and str(folder) == job["out"] and folder.resolve() == folder and not os.path.lexists(folder),
            "occupied, linked or mismatched Table 3 output")
    require(type(job["attempt"]) is int and job["attempt"] > 0 and digest(job["config_hash"]),
            "missing attempt or rollout identity")
    return folder


def authorize(run, job, reg):
    """Verify each grant before calling the worker, which enforces the deployment gate."""
    output(run, job)
    mode, seed, scene = (job[k] for k in ("mode", "seed", "scene"))
    row = adaptive_plan.authorize(run, TASK, mode, seed, scene)
    require(job["config_hash"] == row["config_hash"] and digest(row["train_hash"])
            and job.get("train_hash", row["train_hash"]) == row["train_hash"],
            "assignment differs from frozen plan")
    control = run / "control"
    registry = encoded(reg)
    require(hashlib.sha256(registry).hexdigest() == SCENES_SHA256
            and encoded(read(control / "scenes.json")) == registry
            and job.get("scenes_sha256", SCENES_SHA256) == SCENES_SHA256,
            "wrong Recog 07 scene registry")
    require(job["ablation_id"] == mode and job["parent_mode"] == PARENTS[mode]
            and job["split_sha256"] == reg["split_sha256"]
            and job["protocol_sha256"] == checksum(control / "protocol.json")
            and digest(job["cache_sha256"]) and digest(job["train_revision"], 40),
            "conflicting deployment provenance")
    return {k: row["train_hash"] if k == "train_hash" else job[k] for k in PROVENANCE}
