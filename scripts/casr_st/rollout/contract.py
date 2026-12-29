"""Validate an issued ST assignment and its causal Recog 07 inputs."""
from __future__ import annotations

import hashlib
import os
import re

import adaptive_plan
from adaptive_tac_archive import IDENTITY, indices as native_indices
from adaptive_tac_scenes import SCENES, T1, TASK
from recog07_freeze_report_archive import hexadecimal, parse
from recog07_freeze_rollout_io import encoded
from scripts.casr_st.spec import PARENT, SAMPLING, SPATIAL
from tacmind_rollout import checksum, require

RUN = re.compile(r"st44_45_[0-9]{8}_[0-9]{6}")
# Compact, sorted encoding of the original native development catalog.
SCENES_SHA256 = "dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3"
VARIANT = ("parent_mode", "ablation_id", "visual_sampling", "spatial_rule")
PROVENANCE = ("run_id", "config_hash", "train_hash", "protocol_sha256", "cache_sha256",
              "split_sha256", "train_revision", *VARIANT)


def read(path):
    require(path.is_file() and path.resolve() == path, "missing or linked evidence: " + path.name)
    return parse(path.read_bytes())


def identity(record, expected=None):
    """The six native identifiers and all four ST fields must agree even for equal-shaped siblings."""
    require(isinstance(record, dict), "invalid identity record")
    mode, seed, scene = (record.get(k) for k in ("mode", "seed", "scene"))
    require(record.get("task") == TASK and isinstance(mode, str) and mode in PARENT
            and type(seed) is int and seed in (0, 1, 2)
            and type(scene) is int and scene in SCENES, "outside ST Recog 07")
    require(hexadecimal(record.get("checkpoint_sha256")) and hexadecimal(record.get("revision"), 40),
            "invalid checkpoint or deployment revision")
    require(tuple(record.get(k) for k in VARIANT) == (PARENT[mode], mode, SAMPLING[mode], SPATIAL[mode]),
            "missing or conflicting ST variant")
    for k, v in (("scene_id", scene), ("scene_seed", scene), ("train_seed", seed),
                 ("group", "T1" if scene in T1 else "T2")):
        require(k not in record or (type(record[k]) is type(v) and record[k] == v),
                "conflicting identity: " + k)
    ids = {k: record[k] for k in (*IDENTITY, *VARIANT)}
    if expected is not None:
        require(all(v == expected[k] for k, v in ids.items()), "worker or evidence identity mismatch")
    return ids


def provenance(record):
    require(isinstance(record.get("run_id"), str) and RUN.fullmatch(record["run_id"])
            and hexadecimal(record.get("train_revision"), 40)
            and all(hexadecimal(record.get(k)) for k in
                    ("config_hash", "train_hash", "protocol_sha256", "cache_sha256", "split_sha256")),
            "invalid deployment provenance")
    return {k: record[k] for k in PROVENANCE}


def handshake(reply, job, signed):
    if "input_spec" in reply:
        require(reply["input_spec"] == {k: signed[k] for k in VARIANT},
                "worker input specification mismatch")
        reply = dict(reply["input_spec"], **reply)
    ids = identity(reply, job)
    require(reply.get("bank_sha256") == signed["cache_sha256"]
            and ("config_hash" not in reply or reply["config_hash"] in (signed["config_hash"], signed["train_hash"]))
            and all(reply[k] == v for k, v in signed.items() if k in reply and k != "config_hash"),
            "worker provenance mismatch")
    return ids


def indices(t, mode):
    """Check native metadata against an independent definition in absolute control ticks."""
    require(type(t) is int and t >= 0 and mode in PARENT, "invalid sampling key")
    past = [max(0, i) for i in (range(t-16, t) if SAMPLING[mode] == "short" else range(t-31, t, 2))]
    pads = [max(0, i) for i in range(t-31, t+1)]
    row = dict(rgb_indices=past+[t], touch_indices=pads, length=min(t, 31), current_indices=[t]*4,
               history_source_indices=past, uses_touch=PARENT[mode] != "V")
    native = native_indices(t, mode)
    require(encoded({k: native.get(k) for k in row}) == encoded(row), "wrong native sampling indices")
    wire = dict(valid=t > 0, wire_rgb_indices=row["rgb_indices"],
                wire_touch_indices=pads if row["uses_touch"] else [])
    require(all(encoded(native[k]) == encoded(v) for k, v in wire.items() if k in native),
            "conflicting native sampling metadata")
    return dict(row, **wire)


def location(run, item):
    return run / "rollout" / TASK / f'{item["mode"]}_s{item["seed"]}' / str(item["scene"])


def output(run, job):
    identity(job)
    folder = location(run, job)
    require(run.is_absolute() and run.resolve(strict=True) == run and run.name == job.get("run_id")
            and RUN.fullmatch(run.name) and str(folder) == job.get("out")
            and folder.resolve() == folder and not os.path.lexists(folder),
            "occupied, linked or mismatched ST output")
    require(type(job.get("attempt")) is int and job["attempt"] > 0 and hexadecimal(job.get("config_hash")),
            "missing attempt or rollout identity")
    return folder


def authorize(run, job, reg):
    """Verify each grant before calling the worker, which enforces the deployment gate."""
    output(run, job)
    row = adaptive_plan.authorize(run, TASK, job["mode"], job["seed"], job["scene"])
    require(job["config_hash"] == row["config_hash"]
            and job.get("train_hash", row["train_hash"]) == row["train_hash"]
            and all(row[k] == job[k] for k in VARIANT if k in row),
            "assignment differs from frozen plan")
    signed = provenance(dict(job, train_hash=row["train_hash"]))
    require(job.get("bank_sha256", signed["cache_sha256"]) == signed["cache_sha256"],
            "conflicting bank identity")
    control = run / "control"
    registry = encoded(reg)
    require(hashlib.sha256(registry).hexdigest() == SCENES_SHA256
            and encoded(read(control / "scenes.json")) == registry
            and job.get("scenes_sha256", SCENES_SHA256) == SCENES_SHA256,
            "wrong Recog 07 scene registry")
    require(signed["split_sha256"] == reg["split_sha256"]
            and signed["protocol_sha256"] == checksum(control / "protocol.json"),
            "conflicting deployment provenance")
    return signed
