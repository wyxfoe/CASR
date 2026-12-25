"""Independent checks of validation reductions and training evidence."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s3_train_verify import rmse, verify_log, sha


def test_paired_draw_risk_and_finger_units():
    target = np.zeros((65, 16, 8), dtype="f")
    pred = np.zeros((4, 65, 16, 8), dtype="f")
    # Opposing draws would cancel if one scored the mean trajectory.
    pred[:2, :, 0, :7] = .001
    pred[2:, :, 0, :7] = -.001
    pred[:, :, 8:, 7] = .0001
    result = rmse(pred, target)
    assert result["arm_t1_mrad"] == pytest.approx(1.)
    assert result["arm_first8_mrad"] == pytest.approx(1 / np.sqrt(8))
    assert result["arm_chunk_mrad"] == pytest.approx(.25)
    assert result["finger_t1_um"] == result["finger_first8_um"] == 0.
    assert result["finger_chunk_um"] == pytest.approx(4 / np.sqrt(2))
    with pytest.raises(ValueError, match="arrays"):
        rmse(pred[:3], target)
    pred[-1, -1, -1, -1] = np.nan
    with pytest.raises(ValueError, match="arrays"):
        rmse(pred, target)


def test_stdout_linkage(tmp_path):
    plan = dict(git="a"*40, pid=3, gpu_uuid="test")
    (tmp_path / "policy.pt").write_bytes(b"test payload")
    progress = '{"step": 500, "loss": 0.2, "seconds": 1.0}'
    (tmp_path / "progress.jsonl").write_text(progress)
    tag = "grasp_classify parallel S3"
    start = f'START {tag} {plan["git"]} 3 test'
    result = f'RESULT {tag} {sha(tmp_path / "policy.pt")} [1.2]'
    path = tmp_path / "train.log"
    log = f"{start}\n{tag} {progress}\n{result}\n"
    path.write_text(log)
    assert verify_log(tmp_path, tmp_path, plan, "parallel", [1.2])[0]["step"] == 500
    for broken in (log + result, log.replace("0.2", "0.1"), log.replace("parallel", "query"),
                   log.replace("3 test", "4 test"), log.replace("[1.2]", "[1.1]")):
        path.write_text(broken)
        with pytest.raises(ValueError, match="stdout"):
            verify_log(tmp_path, tmp_path, plan, "parallel", [1.2])
