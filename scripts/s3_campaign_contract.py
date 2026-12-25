"""S3 development identities. No legacy lookup by fusion name or shape.

The batch ledger controls which new jobs may run. All sources are Git objects.
This pure-Python module is also imported from the Isaac worker.
"""
from __future__ import annotations

from pathlib import Path
import re

from campaign_shared import HISTORY, SCENES, config as prior_config, digest, job_spec as prior_spec
from campaign_shared_plan import read, sha

BASE = "2041245a1db2f7b40d5d5c4431c817e352ac66c3"
OLD_RUN = "uni_20261225_083247"
VISION = "51e4f60d40f0317d18b12b5e289c6a5e363b892f255c63e7eec1744d70142ea7"
CACHE = "9673cbbbafabc269c9bbc09970ce4e2b022d7e5b54ee551c13653206f07c99fc"
JOBS = {"s3_parallel": "parallel", "s3_query": "query"}
MODES = ("vision", *JOBS.values())
LABELS = {8800: "rough", 8801: "rough", 8802: "plain", 8803: "rough", 8804: "plain"}
PAD = {"rough": "orange", "plain": "green"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def vision_job():
    """Only for reading the sealed reference, never a train or rollout key."""
    return prior_spec(OLD_RUN, "b_s3", "8fe2f8d8359d016cd6be61db0428f32fd19ba21c", VISION)


def config(job_id):
    require(job_id in JOBS, "new S3 jobs are limited to Parallel and Query")
    return dict(prior_config("b_s3"), job_id=job_id, mode=JOBS[job_id])


def train_spec(run_id, job_id, source_sha):
    cfg = config(job_id)
    require(re.fullmatch(r"uni_[0-9]{8}_[0-9]{6}", run_id) and run_id != OLD_RUN,
            "invalid or historical run")
    require(re.fullmatch(r"[0-9a-f]{40}", source_sha), "bad training revision")
    return dict(cfg, run_id=run_id, source_sha=source_sha, config_sha256=digest(cfg))


def job_spec(run_id, job_id, source_sha, checkpoint_sha256, train_sha):
    cfg = train_spec(run_id, job_id, train_sha)
    require(re.fullmatch(r"[0-9a-f]{40}", source_sha), "bad deployment revision")
    require(re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256 or "") and
            checkpoint_sha256 not in (*HISTORY.values(), VISION), "missing or historical checkpoint")
    return dict(cfg, source_sha=source_sha, checkpoint_sha256=checkpoint_sha256, train_sha=train_sha)


def validate(spec, *, training=False):
    args = (spec["run_id"], spec["job_id"], spec["source_sha"])
    expected = (train_spec(*args) if training else
                job_spec(*args, spec["checkpoint_sha256"], spec["train_sha"]))
    require(digest(expected) == digest(spec), "S3 config identity mismatch")
    return expected


def read_train(path):
    return validate(read(path), training=True)


def read_job(path):
    return validate(read(path))


def verify_receipt(folder, job):
    """Bind a new model to this batch before forwarding any input to it."""
    folder = Path(folder)
    validate(job)
    r = read(folder / "train_verified.json")
    want = dict(run_id=job["run_id"], job_id=job["job_id"], schema="S3", mode=job["mode"],
                variant="native", cond_dim=8, seed=0, step=8000,
                weights_sha256=job["checkpoint_sha256"], config_sha256=job["config_sha256"],
                git_sha=job["train_sha"])
    require(digest({k: r.get(k) for k in want}) == digest(want), "S3 train receipt mismatch")
    require(sha(folder / "policy.pt") == want["weights_sha256"], "S3 weights hash mismatch")
    return r
