"""Validate an issued Direct temporal assignment and its causal Recog 07 inputs."""
from __future__ import annotations

import hashlib
import os
import re

import adaptive_plan
from adaptive_tac_archive import indices as native_indices
from adaptive_tac_scenes import TASK
from recog07_freeze_report_archive import hexadecimal
from recog07_freeze_rollout_io import encoded
from scripts.casr_st.spec import DIRECT_TEMPORAL, PARENT, SAMPLING, SPATIAL
from scripts.casr_st.rollout.contract import (
    PROVENANCE, SCENES_SHA256, VARIANT, handshake, identity as st_identity, location, read,
)
from tacmind_rollout import checksum, require

RUN = re.compile(r"table3_direct_temporal_[0-9]{8}_[0-9]{6}")
EXPECTED = {"D_SHORT": "short", "D_CUR": "current"}


def active():
    """D rejects historical ST assignments, even if the caller forgot to opt in."""
    require(DIRECT_TEMPORAL and os.getenv("CASR_DIRECT_TEMPORAL") == "1"
            and SAMPLING == EXPECTED and PARENT == {m: "D" for m in EXPECTED}
            and SPATIAL == {m: "intact" for m in EXPECTED}, "Direct temporal contract inactive")


def identity(record, expected=None):
    active()
    return st_identity(record, expected)


def provenance(record):
    require(isinstance(record.get("run_id"), str) and RUN.fullmatch(record["run_id"])
            and hexadecimal(record.get("train_revision"), 40)
            and all(hexadecimal(record.get(k)) for k in
                    ("config_hash", "train_hash", "protocol_sha256", "cache_sha256", "split_sha256")),
            "invalid deployment provenance")
    return {k: record[k] for k in PROVENANCE}


def indices(t, mode):
    """Check native metadata against an independent definition in absolute control ticks."""
    active()
    require(type(t) is int and t >= 0 and mode in PARENT, "invalid sampling key")
    current = mode == "D_CUR"
    past = [t]*16 if current else [max(0, i) for i in range(t-16, t)]
    pads = [max(0, i) for i in range(t-31, t+1)]
    row = dict(rgb_indices=past+[t], touch_indices=pads, length=min(t, 31), current_indices=[t]*4,
               history_source_indices=[t]*4 if current else past, uses_touch=True)
    native = native_indices(t, mode)
    require(encoded({k: native.get(k) for k in row}) == encoded(row), "wrong native sampling indices")
    wire = dict(valid=t > 0, wire_rgb_indices=[t] if current else row["rgb_indices"], wire_touch_indices=pads)
    require(all(encoded(native[k]) == encoded(v) for k, v in wire.items() if k in native),
            "conflicting native sampling metadata")
    return dict(row, **wire)


def output(run, job):
    identity(job)
    folder = location(run, job)
    require(run.is_absolute() and run.resolve(strict=True) == run and run.name == job.get("run_id")
            and RUN.fullmatch(run.name) and str(folder) == job.get("out")
            and folder.resolve() == folder and not os.path.lexists(folder),
            "occupied, linked or mismatched Direct output")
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
    protocol = read(control / "protocol.json")
    require(protocol["run_id"] == run.name and protocol["banks"][signed["visual_sampling"]] == signed["cache_sha256"],
            "wrong visual feature bank")
    require(protocol["training_revision"] == signed["train_revision"], "wrong training revision")
    return signed
