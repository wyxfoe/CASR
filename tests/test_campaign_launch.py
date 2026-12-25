import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import campaign_launch as launch
from campaign_shared_plan import jobs, missing, spec_for, validate_plan, write


def test_manifest_excludes_every_reused_job(tmp_path):
    root = tmp_path/"uni_20261225_083247"
    (root/"orchestrator").mkdir(parents=True)
    plan = jobs(root, "a"*40)
    write(root/"orchestrator"/"plan.json", plan)
    assert len(plan["evaluate"]) == 25
    assert [r["schema"] for r in plan["train"]] == ["S2","S3"]
    assert [r["job_id"] for r in plan["evaluate"] if r["scene"]==8800] == list(launch.JOBS)
    assert sum(r["mode"]=="vision" for r in plan["evaluate"])==10
    with pytest.raises(ValueError):
        spec_for(root, "a_query", "train","a"*40)
    with pytest.raises(FileNotFoundError):
        spec_for(root, "b_s3", "evaluate","a"*40)
    assert spec_for(root,"b_s2","train","a"*40)["checkpoint_sha256"] is None
    plan["train"][0]["indices"][0] = -1
    (root/"orchestrator"/"plan.json").unlink()
    write(root/"orchestrator"/"plan.json",plan)
    with pytest.raises(ValueError):
        validate_plan(root)


def test_recovery_preserves_completed_failures(tmp_path):
    ledger = jobs(tmp_path/"uni_20261225_083247", "a"*40)
    first = dict(ledger["evaluate"][0], receipt="f"*64, success=False)
    assert missing(ledger,[first]) == ledger["evaluate"][1:]
    with pytest.raises(ValueError):
        missing(ledger,[first,dict(first,success=True)])
    with pytest.raises(ValueError):
        missing(ledger,[dict(first,scene=8805)])
    with pytest.raises(ValueError):
        missing(ledger,[dict(first,receipt="")])


def test_no_retry_or_unverified_hardware(monkeypatch,tmp_path):
    (tmp_path/"started.json").touch()
    with pytest.raises(ValueError, match="already attempted"):
        launch.launch(SimpleNamespace(train=True),tmp_path,{})
    uuid = "GPU-"+"a"*36
    monkeypatch.setattr(launch,"remote",lambda *_: f"{uuid}, NVIDIA H200, 1, 0\n321\n")
    with pytest.raises(ValueError, match="busy"):
        launch.check_device("model",uuid)
    monkeypatch.setattr(launch,"remote",lambda *_: f"{uuid}, NVIDIA H200, 1, 0\n")
    with pytest.raises(ValueError, match="occupied"):
        launch.check_device("sim",uuid)
