"""Independent controller checks on fabricated receipts only, no deployment work."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recog07_freeze_dispatch import PROJECT, atomic
from recog07_freeze_reconcile import full, verify_episode


def test_missing_is_unscored_in_all_thirty_positions(tmp_path):
    data = full(tmp_path / PROJECT)
    assert data["steps"] == data["valid"] == data["accepted"] == 0
    assert len(data["gaps"]) == 36
    assert len(data["counts"]) == 6
    for m in data["counts"].values():
        assert m["pct"] is None and not m["valid"] and m["median_mae_mrad"] is None


def test_unofficial_cannot_be_failure(tmp_path):
    assert verify_episode(None, tmp_path, dict(official_valid=False, success=None))["success"] is None
    with pytest.raises(ValueError):
        verify_episode(None, tmp_path, dict(official_valid=False, success=False))


@pytest.mark.parametrize("ok", [False, True])
def test_retains_official_without_video(tmp_path, ok):
    native = dict(score_complete=True, score_type="nominal", seeds=[9000], control_hz=20,
                  replan_every_steps=4, max_steps=552, successes=int(ok),
                  episodes=[dict(seed=9000, steps=552, status="completed",
                                 perturbation={"enabled":False}, reason="fixture",
                                 goal_status={"success":ok}, success=ok)])
    atomic(tmp_path/"results.json", native)
    info = dict(official_valid=True, success=ok, steps=552, scene_seed=9000,
                window="R4", archive_complete=False)
    out = verify_episode(None, tmp_path, info)
    assert out["success"] is ok and out["valid"] and not out["archive_complete"]
    with pytest.raises(ValueError):
        verify_episode(None, tmp_path, dict(info, success=not ok))
