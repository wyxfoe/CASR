import json
import math

import numpy as np
import pytest

from adaptive_audit.offline import evaluate, fr3_grids, fr3_tables, pool, sufficient
from adaptive_audit.training import check_log, conflicts


def test_native_grid_and_averaging_order():
    grids = fr3_grids()
    assert [len(grids[t, "val"]) for t in ("cap", "draw", "dispense", "gauze")] == [4057, 2890, 1735, 1321]
    ids = grids["gauze", "val"]
    n = len(ids)
    x = np.zeros((n, 16, 8), "f")
    y = np.zeros((4, n, 16, 8), "f")
    y[0, ..., :7] = 1.
    y[1, ..., :7] = -1.
    y[3, ..., 7] = .5
    ref = dict(draws=4, windows=n, action_elements=y.size, joint_rmse_mrad=1000/np.sqrt(2).item(),
               gripper_rmse=.25)
    data = dict(ids=ids, pred=y, target=x)
    result, demos = evaluate(data, ref, "gauze", "Full", 0, n)
    assert result["demos"] == len(demos) == 21
    assert result["joint_rmse_mrad"] == pytest.approx(707.106781)
    assert result["gripper_rmse"] == .25
    x[1, 0, 2] = 1.
    with pytest.raises(ValueError, match="overlapping"):
        evaluate(data, ref, "gauze", "Full", 0, n)


def test_paired_demos_not_pooled_as_seeds():
    rows = []
    for mode in ("Full", "V"):
        for seed in range(3):
            for ep in (0, 1):
                e = np.ones((4, ep+1, 16, 8))*(mode == "Full")*ep
                rows.append(dict(task="cap", mode=mode, seed=seed, episode=ep, windows=ep+1,
                                 **pool([sufficient(e)])))
    result = fr3_tables(rows)
    row = result["fr3_paired"][0]
    assert len(result["fr3_independent"]) == 4
    aggregate = next(r for r in result["fr3_summary"] if r["mode"] == "Full" and r["seed"] == "all")
    assert aggregate["joint_rmse_mrad_equal_demo_mean"] == pytest.approx(500)
    assert aggregate["joint_rmse_mrad"] == pytest.approx(1000*np.sqrt(2/3))
    assert row["demos"] == 2 and row["seeds"] == [0, 1, 2]
    assert row["delta"] == pytest.approx(1000*np.sqrt(2/3))
    assert row["ci95_low"] == 0 and row["ci95_high"] == 1000


def test_log_gap_and_recovery():
    def log(k):
        lr = .0002*min(k/250, 1)*(.525+.475*math.cos(math.pi*max(0, k-250)/7750))
        return json.dumps(dict(step=k, seconds=k, lr=lr, grad=1., loss=1., peak_bytes=10))
    rows = [log(i) for i in (1, *range(250, 8001, 250))]
    assert check_log("\n".join(rows[:6]+rows[5:])) == 1
    with pytest.raises(ValueError, match="missing"):
        check_log("\n".join(rows[:-1]))


def test_both_sides_quarantined():
    common = dict(cache_sha256="a", split_sha256="a", sensor_sha256="b", stats_sha256={},
                  ids_sha256="d", target_sha256="t", _probe_ids=[], _init={"same": "hash"})
    models = {("cap", m, 0): dict(**common, checkpoint_sha256=m, streams=dict(order=m)) for m in ("D", "V")}
    assert set(conflicts(models)) == set(models)
