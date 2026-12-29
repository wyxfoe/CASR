import hashlib

import numpy as np
import pytest

from four_policy.audit.__main__ import rebuild
from four_policy.audit.common import (ADAPT, NA, NEW, PAPER, ROOT, T, U, dp_noise,
                                      material, read)
from four_policy.audit.history import historical, layouts
from four_policy.audit.receipts import combine, key, weights
from four_policy.audit.sim import grouped, paired, stage_rows


def test_same_seed_and_scene_then_cluster_not_iid():
    # An unbalanced toy fixture distinguishes episode and scene weightings.
    rows = []
    for scene, seeds in ((9000, range(3)), (9001, [0])):
        for seed in seeds:
            for method in ("V", "NF"):
                rows.append(dict(queue="T1", scene=scene, seed=seed, method=method,
                                 success=int((method == "NF") == (scene == 9000))))
    summary, _ = paired(rows)
    row, = [r for r in summary if r["queue"] == "T1" and r["control"] == "Vision"]
    assert row["pairs"] == 4 and row["wins"] == 3 and row["losses"] == 1
    assert row["delta_pp"] == "50" and row["scene_mean_delta_pp"] == "0"
    assert row["ci95_low_pp"] == "-100" and row["ci95_high_pp"] == "100"
    assert row["s0_success_delta"] == 0 and row["s1_delta_pp"] == "100"


def test_stage_denominators():
    sample = [dict(success=1, correct_lift=1), dict(success=0, correct_lift=1),
              dict(success=0, correct_lift=0), dict(success=1, correct_lift=NA)]
    a, b = stage_rows(sample, {"queue": "T2"}, "0")
    assert (a["numerator"], a["denominator"]) == (2, 3)
    assert (b["numerator"], b["denominator"]) == (1, 2)
    assert b["missing_auxiliary"] == 1
    _, b = stage_rows(sample[2:], {"queue": "T2"}, "0")
    assert b["denominator"] == 0 and b["percent"] == NA


def test_historical_intervals_and_repeatable_output(tmp_path):
    summary, scenes = paired(historical())
    r, = [x for x in summary if x["queue"] == "T2" and x["control"] == "Vision"]
    assert [r[k] for k in ("wins", "ties", "losses")] == [5, 27, 13]
    assert [r[f"s{i}_success_delta"] for i in range(3)] == [-3, -4, -1]
    selected = [x for x in scenes if x["queue"] == "T2" and x["control"] == "Vision"]
    rng = np.random.default_rng(20261230)
    vals = np.array([x["success_delta"] / 3 for x in selected])
    interval = np.percentile(rng.choice(vals, size=(10000, 15)).mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose([float(r["ci95_low_pp"]), float(r["ci95_high_pp"])], interval*100)
    d1, d2 = tmp_path / "one", tmp_path / "two"
    assert rebuild(d1)["missing"] == 80
    rebuild(d2)
    assert all(p.read_bytes() == (d2 / p.name).read_bytes() for p in d1.iterdir())
    assert [r["method"] for r in read(d1 / "sim_main.csv")] == list(PAPER.values())
    assert len(read(d1 / "sim_per_episode.csv")) == len(read(d1 / "video_index.csv")) == 220
    with pytest.raises(ValueError, match="fresh"):
        rebuild(d1)
    with pytest.raises(ValueError, match="incomplete"):
        rebuild(tmp_path / "strict", strict=True)


def test_whole_matrix_key_handling_with_synthetic_moments():
    geometry = layouts(ROOT / ADAPT / "data")
    fake = []
    for task, method, seed, scene in sorted(NEW):
        def h(what):
            return hashlib.sha256(str(what).encode()).hexdigest()
        row = dict(task=task, method=method, seed=seed, scene=scene,
                   checkpoint_sha256=h((task, method, seed)), receipt_sha256=h((task, method, seed, scene)),
                   steps=300 if task == U else 552, success=0,
                   reason="step_limit" if task == U else "policy time limit")
        if method == "diffusion":
            row.update(noise_seed0=dp_noise(task, scene))
        if task == T:
            row.update(permutation=geometry[scene]["permutation"], target_slot=geometry[scene]["target_slot"])
        else:
            row.update(choice=material(scene))
        fake.append(row)
    combined = combine(ROOT, fake)
    assert len({key(r) for r in combined}) == 300 and len(weights(combined)) == 24
    main, seeds, stages, _ = grouped(combined)
    assert all(x["missing"] == 0 for x in seeds)
    assert all(x["T2_valid"] == 45 and x["U1_valid"] == x["T1_valid"] == 15 for x in main)
    assert all(x["percent"] == NA for x in stages if x["method"] == "DP-VT" and x["queue"] == "T1")
