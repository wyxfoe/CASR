"""Training reports require all three distinct, aligned policies and complete progress."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s3_train_report import MODES, build, check_comparison


def examples():
    common = dict(schema="S3", variant="native", cond_dim=8, seed=0, step=8000, batch=128,
                  train_windows=515, val_windows=65, draws=4, params=23137289,
                  cache_sha256="0"*64, order_sha256="1"*64, initial_sha256="2"*64)
    reports = []
    for i, mode in enumerate(MODES):
        summary = dict(common, mode=mode, run_id="history" if i == 0 else "current",
                       git_sha="a"*40 if i == 0 else "b"*40, weights_sha256=str(i)*64)
        transfer = dict(gpu=str(i), start="2026-12-25T10:00:00Z", end="2026-12-25T10:02:00Z")
        reports.append(dict(summary=summary, transfer=transfer,
                            curve=[dict(step=k) for k in range(500, 8001, 500)]))
    return reports


def test_no_duplicate_missing_or_unpaired_jobs():
    reports = examples()
    assert len(check_comparison(reports)) == 3
    for bad in (reports[:2], reports + [reports[0]], [*reports[:2], reports[1]]):
        with pytest.raises(ValueError, match="duplicate"):
            check_comparison(bad)
    for k in ("seed", "params", "step", "draws", "initial_sha256", "order_sha256",
              "git_sha", "run_id", "cache_sha256"):
        bad = deepcopy(reports)
        bad[2]["summary"][k] = None
        with pytest.raises(ValueError):
            check_comparison(bad)


def test_reject_shared_device_overlap_or_missing_loss():
    reports = examples()
    reports[2]["transfer"]["gpu"] = reports[1]["transfer"]["gpu"]
    with pytest.raises(ValueError, match="overlapping"):
        check_comparison(reports)
    reports[2]["transfer"]["start"] = "2026-12-25T10:02:00Z"
    reports[2]["transfer"]["end"] = "2026-12-25T10:04:00Z"
    assert len(check_comparison(reports)) == 3
    reports[2]["curve"].pop(3)
    with pytest.raises(ValueError, match="curve"):
        check_comparison(reports)


def test_no_overwrite_existing_report(tmp_path):
    with pytest.raises(ValueError, match="new"):
        build(tmp_path, tmp_path, tmp_path)
