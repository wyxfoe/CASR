import json
from pathlib import Path

import pytest

from scripts.four_policy.master.plan import (ALLOWED, ALL, REV, SOURCE, TRAIN, U, T, coverage,
                                            history, index, rollout, sha, spec, training, verify_plan)
from scripts.four_policy.master.fit import check_folder, command, publish


def test_census_and_residuals():
    root = Path(__file__).resolve().parents[3]/"docs/results"/SOURCE/"tables"
    weights, done, ledger = history(root)
    assert (len(weights), len(done), len(ledger)) == (17, 220, 300)
    assert sum(r["success"] == "1" for r in done.values()) == 103
    assert all(len(v["receipt_sha256"]) == 64 for v in done.values())
    assert {k[:3] for k in ALLOWED} == TRAIN
    assert all(k[1] in ("ACT-VT", "DP-VT") for k in TRAIN)
    assert not set(done).intersection(ALLOWED)
    assert len(ALL) == len(done) + len(ALLOWED)
    rows = list(coverage(ledger, done))
    assert all(r["success"] == "N/A" for r in rows if r["status"] == "pending")
    assert len(set(x["book"] for x in rows)) == 300
    v = next(iter(done.values()))
    with pytest.raises(ValueError, match="multiple"):
        index([v, dict(v, revision="renamed", success=str(1-int(v["success"])))])


def test_freeze_rejects_tampered_scope_even_rehashed(tmp_path):
    p = tmp_path/"plan"
    spec0 = spec()
    assert len(spec0["train"]) == 7
    assert len(spec0["rollout"]) == 80
    assert {s["seed"] for s in spec0["train"] if s["task"] == U} == {1, 2}
    assert spec0["tasks"][U]["execute"] == dict(act=[0, 8], diffusion=[1, 9])
    assert spec0["tasks"][T]["execute"] == dict(diffusion=[1, 5])
    def save():
        p.write_text(json.dumps(dict(protocol=spec0, base=REV)))
    save()
    digest = sha(p)
    verify_plan(p, digest)
    spec0["rollout"][0]["scene"] = 9120
    save()
    with pytest.raises(ValueError, match="digest"):
        verify_plan(p, digest)
    with pytest.raises(ValueError, match="unapproved"):
        verify_plan(p, sha(p))


def test_one_weight_per_seed_for_both_scene_groups(tmp_path):
    for k in TRAIN:
        job = training(k)
        matches = [rollout(s) for s in ALLOWED if s[:3] == k]
        assert {s["train"] for s in matches} == {job["key"]}
        assert len(matches) == (5 if k[0] == U else 20)
        assert job["sampler_seed"] == k[2]+1000
        cmd = command(tmp_path, tmp_path.parent, job, "train")
        assert cmd[cmd.index("--seed")+1] == str(k[2])
        assert ("--method" in cmd) == (k[0] == U)
        if k[0] == T:
            assert "--resume" not in cmd
            assert "--resume" in command(tmp_path, tmp_path.parent, job, "resume")
            with pytest.raises(ValueError):
                command(tmp_path, tmp_path.parent, job, "check")


def test_fit_exclusive_and_explicit_resume(tmp_path):
    d = tmp_path/"work"
    attempts = tmp_path/"claims"
    a = attempts/"first"
    a.mkdir(parents=True)
    check_folder(d, "train", attempts)
    publish(a/"entered.json", dict(phase="train"))
    with pytest.raises(FileExistsError):
        publish(a/"entered.json", dict(phase="train"))
    with pytest.raises(ValueError, match="unresolved"):
        check_folder(d, "train", attempts)
    d.mkdir()
    publish(d/"manifest.json", {})
    publish(a/"exit.json", dict(exitcode=1))
    for p in ("resume", "train", "check", "validate"):
        with pytest.raises(ValueError):
            check_folder(d, p, attempts)
    (d/"recovery").mkdir()
    publish(d/"recovery/latest.json", {})
    check_folder(d, "resume", attempts)
    publish(d/"trained.json", {})
    with pytest.raises(ValueError):
        check_folder(d, "resume", attempts)
    check_folder(d, "validate", attempts)
    publish(d/"completed.json", {})
    for p in ("resume", "train", "check", "validate"):
        with pytest.raises(ValueError, match="completed"):
            check_folder(d, p, attempts)
