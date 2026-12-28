"""Coordinator receipts can arrive before scene files, including after infrastructure review."""
import json
from pathlib import Path

import pytest

from adaptive_audit.core import UNI, sha
from adaptive_audit.dispatch import verify_control


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_partial_signed_receipt_and_review(tmp_path):
    c = tmp_path/"control"
    f = tmp_path/"episode"
    key = dict(task=UNI, mode="Full", seed=0, scene=8801)
    row = dict(**key, completed=False, status="missing", executed=False, config_hash="1"*64)
    meta = dict(**key, revision="rev", checkpoint_sha256="2"*64)
    job = dict(**meta, run_id=tmp_path.name, out="unused", config_hash=row["config_hash"])
    save(c/"grants/U_000_1.json", dict(**job, attempt=1))
    verify_control(c, row, 0, f)
    assert row["status"] == "partial" and not row["executed"]
    save(c/"grants/U_000_2.json", dict(**job, attempt=2))
    save(c/"infra/U_000_1.json", dict(no_official_outcome=False, archive=True, cause="review"))
    with pytest.raises(ValueError, match="reviewed"):
        verify_control(c, row, 0, f)
    save(c/"infra/U_000_1.json", dict(no_official_outcome=True, archive=True, cause="review"))
    done = dict(**meta, success=False, steps=300, reason="step_limit")
    save(c/"receipts/U_000.json", dict(**done, out="unused", completed_sha256="3"*64))
    verify_control(c, row, 0, f)
    assert row["grants"] == 2 and row["executed"] and row["official_success"] is False
    save(f/"completed.json", done)
    row["completed"] = True
    with pytest.raises(ValueError, match="central archive"):
        verify_control(c, row, 0, f)
    save(c/"receipts/U_000.json", dict(**done, out="unused", completed_sha256=sha(f/"completed.json")))
    verify_control(c, row, 0, f)
    save(f/"completed.json", dict(done, success=True))
    with pytest.raises(ValueError, match="success"):
        verify_control(c, row, 0, f)
