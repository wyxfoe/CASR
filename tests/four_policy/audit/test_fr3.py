import math

import pytest

from four_policy.audit.common import PAPER, read
from four_policy.audit.fr3 import GRID, KEYS, PENDING, aggregate, export, moments, pool


def test_joint_and_gripper_denominators_are_separate():
    small = dict(joint_sse_rad2=0., joint_n=112, gripper_sse=16., gripper_n=16)
    large = dict(joint_sse_rad2=336., joint_n=336, gripper_sse=0., gripper_n=48)
    combined = pool([small, large])
    assert combined["joint_rmse_mrad"] == 1000 * math.sqrt(0.75)
    assert combined["gripper_rmse"] == 0.5
    with pytest.raises(ValueError, match="moments"):
        pool([dict(small, joint_sse_rad2=math.nan)])
    with pytest.raises(ValueError, match="denominator"):
        moments(dict(windows="1", draws="4", joint_n="112", grip_n="16"), 1, 4, vt=True)


def test_registry_grid_and_pooled_results(tmp_path):
    registry, seeds, pooled = aggregate()
    assert registry.keys() == seeds.keys() == KEYS
    assert len(pooled) == 12
    for (task, method), values in pooled.items():
        windows = GRID[task][-1]
        draws = 1 if method == "act" else 4
        assert values["gripper_n"] == windows * 3 * 16 * draws
        assert values["joint_n"] == 7 * values["gripper_n"]
    assert pooled["cap", "act"]["joint_rmse_mrad"] == pytest.approx(42.77066797807305)
    assert pooled["gauze", "diffusion"]["gripper_rmse"] == pytest.approx(.1002, abs=.00005)
    assert pooled["cap", "V"]["joint_rmse_mrad"] == pytest.approx(28.95435140749529)
    export(tmp_path, seeds, pooled)
    rows = read(tmp_path / "fr3_offline.csv")
    assert [r["method"] for r in rows] == list(PAPER.values())
    assert rows[3]["status"] == PENDING
    assert all(v == "N/A" for k, v in rows[3].items() if "rmse" in k)
    with pytest.raises(FileExistsError):
        export(tmp_path, seeds, pooled)
