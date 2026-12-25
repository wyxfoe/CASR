"""Identity and scene handshake shared by the two S3 peers. No Isaac or model imports."""
from __future__ import annotations

import os
from pathlib import Path
import re

import numpy as np

from campaign_shared import digest
from s3_campaign_contract import read_job, validate
from tacmind_rollout import checksum, require
from uni_eval_protocol import identity, implementation, match, request_id
from openvitac_transfer import receive, send

# Pinned against the original b_s3 plan, independently of both new packages.
BASE_CODE = "bbbeb6ebc6413b059acdc16622244eaadf05beaf95d428df8e5e122d1b61268a"
SIMULATOR = "a5215cd9fa24feac8625de4d16ffa5d23838f6835f48c47eaa8e8cbc6ac470e7"
INSTRUCTION = "93978af8905c694f95cafdf76e9adbf29a071a178a3d49d8e4538ca465267754"
EXTRA = ("s3_campaign_contract.py", "campaign_shared_plan.py", "s3_train_load.py",
         "s3_eval_protocol.py", "s3_eval_sim.py", "s3_eval_worker.py")


def deployed_job(path):
    job = read_job(path)
    require(job["source_sha"] == os.environ.get("CASR_GIT_REVISION"), "wrong evaluation package")
    return job


def code_hashes(job):
    base = implementation(job)
    require(digest(base) == BASE_CODE, "historical implementation changed")
    return {**base, **{name: checksum(Path(__file__).with_name(name)) for name in EXTRA}}


def attempt_id(output):
    attempt = Path(output).parent.name
    require(re.fullmatch(r"[0-9]{2}", attempt) and attempt != "00", "expected JOB/NN/inputs or JOB/NN/sim")
    return attempt


def peer_id(job, archive, code, attempt):
    validate(job)
    return dict(**identity(job, archive, code), attempt=np.array([int(attempt)], "i8"))


def begin_scene(channel, peer, job, scene, *, model):
    """Both ends must agree before the simulator enters reset for this scene."""
    key = dict(**peer, begin=request_id(job, scene, 0)["key"])
    if model:
        send(channel, **key)
        match(receive(channel), key)
    else:
        match(receive(channel), key)
        send(channel, **key)
