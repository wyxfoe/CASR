"""Refuse a shape-compatible replacement or a fallback to the S1 weights."""
import pytest
from campaign_shared import HISTORY, config as old_config
from campaign_shared_plan import sha, write
import s3_campaign_contract as s3

RUN = "uni_20261225_103526"
GIT = "f" * 40


def test_no_fallback_and_shared_selection(tmp_path):
    assert s3.vision_job()["checkpoint_sha256"] == s3.VISION
    for mode in ("parallel", "query"):
        key = "s3_" + mode
        cfg = s3.config(key)
        assert cfg == dict(old_config("b_s3"), mode=mode, job_id=key)
        assert "checkpoint_sha256" not in s3.train_spec(RUN, key, GIT)
        for ck in (None, s3.VISION, *HISTORY.values()):
            with pytest.raises(ValueError):
                s3.job_spec(RUN, key, GIT, ck, GIT)
    for key in ("b_s3", "a_parallel", "s3_vision", "s3_hybrid"):
        with pytest.raises(ValueError):
            s3.train_spec(RUN, key, GIT)
    with pytest.raises(ValueError):
        s3.train_spec(s3.OLD_RUN, "s3_query", GIT)


def test_job_receipt_cannot_cross_routes(tmp_path):
    model = tmp_path / "policy.pt"
    model.write_bytes(b"identity fixture")
    job = s3.job_spec(RUN, "s3_query", GIT, sha(model), "a"*40)
    write(tmp_path / "job.json", job)
    assert s3.read_job(tmp_path / "job.json") == job
    write(tmp_path / "train_verified.json", dict(run_id=RUN, job_id="s3_query", schema="S3",
          mode="query", variant="native", cond_dim=8, seed=0, step=8000,
          weights_sha256=sha(model), config_sha256=job["config_sha256"], git_sha="a"*40))
    s3.verify_receipt(tmp_path, job)
    for edit in ({"mode": "parallel"}, {"cond_dim": 32}, {"variant": "physical_zero"},
                 {"train_seed": False}, {"run_id": RUN[:-1]+"7"}, {"train_sha": GIT}):
        with pytest.raises(ValueError):
            s3.verify_receipt(tmp_path, dict(job, **edit))
    with pytest.raises(ValueError):
        s3.verify_receipt(tmp_path, s3.job_spec(RUN, "s3_parallel", GIT, sha(model), "a"*40))
    model.write_bytes(b"unrelated")
    with pytest.raises(ValueError):
        s3.verify_receipt(tmp_path, job)
