"""Exercise the fixed contrasts and resampling law independently of result tables."""
from itertools import product

import numpy as np
import pytest

from scripts.casr_st.inventory.acceptance.common import POSE, SCENE, SEEDS
from scripts.casr_st.inventory.acceptance.statistics import CONTRASTS, bootstrap, effects, estimate, matched


def observation(success, lift=1, pixel="x", pose="a"):
    return dict(success=success, correct_lift=lift, first_cameras_sha256=pixel, first_rgb_sha256=pixel,
                layout_sha256="layout", first_noise_sha256="noise", **dict.fromkeys(POSE, pose))


def test_frozen_resampling():
    weights, signature = bootstrap()
    assert signature == "dba8f2950a79850455c8c64da161e63f973aff46643daa44b0940657960be864"
    assert not weights.flags.writeable
    assert weights.shape == (10000, 20) and (weights.sum(axis=1) == 20).all()
    draws = np.random.default_rng(20261229).choice(20, size=(10000, 20), replace=True)
    values = np.arange(20) % 3 - 1
    result = estimate(zip(SCENE, values))
    ci = np.percentile(values[draws].mean(axis=1)*100, [2.5, 97.5])
    assert result["valid_draws"] == 10000
    assert [result["ci95_low_pp"], result["ci95_high_pp"]] == pytest.approx(ci)


def test_unequal_coverage():
    # Three seeds in one scene, one in the other. The estimands differ.
    values = [(9000, 1)]*3 + [(9100, -1)]
    calc = estimate(values)
    assert calc["delta_pp"] == 0 and calc["pooled_delta_pp"] == 50
    raw = np.random.default_rng(20261229).choice(SCENE, size=(10000, 20))
    assert calc["valid_draws"] == np.isin(raw, [9000, 9100]).any(axis=1).sum()
    assert estimate([])["delta_pp"] is None
    assert estimate([(9000, 0)]*3)["ci95_low_pp"] is None


@pytest.mark.parametrize("name", ("S_NF-S_D", "S_NF-S_V", "T_NF-T_V"))
def test_interactions_use_four_common_arms(name):
    arms = CONTRASTS[name]
    rows = {(m, 0, 9000): observation(v) for m, v in zip(arms, (1, 0, 0, 1))}
    rows.update({(m, 0, 9001): observation(v) for m, v in zip(arms, (0, 1, 1))})
    pairs = list(matched(rows, name))
    assert len(pairs) == 1 and pairs[0]["success_delta"] == 2 and pairs[0]["correct_lift_delta"] == 0
    rows[arms[3], 0, 9001] = observation(0)
    assert [r["success_delta"] for r in matched(rows, name)] == [2, -2]
    records, _, _ = effects(rows)
    pooled, = [x for x in records if x["contrast"] == name and x["metric"] == "success"
               and x["seed"] == x["subset"] == "all"]
    assert pooled["delta_pp"] == 0 and pooled["common_pairs"] == 2 and pooled["left_num"] is None
    assert pooled["wins"] == pooled["losses"] == 1


def test_strict_matching_is_separate_from_pixels_and_outcomes():
    rows = {("NF", 0, 9000): observation(1), ("NF_SHORT", 0, 9000): observation(0, pixel="y"),
            ("NF", 1, 9000): observation(0), ("NF_SHORT", 1, 9000): observation(1, pose="b")}
    summary, pairs, _ = effects(rows)
    assert [r["strict"] for r in pairs] == [1, 0]
    assert pairs[0]["first_rgb_equal"] == 0
    all_keys, strict = [r for r in summary if r["contrast"] == "T_NF" and r["metric"] == "success"
                        and r["seed"] == "all"]
    assert all_keys["pairs"] == 2 and all_keys["delta_pp"] == 0
    assert strict["pairs"] == 1 and strict["delta_pp"] == 100
    assert strict["common_pairs"] == 2 and strict["left_only"] == 1 and strict["both"] == 0
    rows["NF", 0, 9000]["first_noise_sha256"] = "another draw"
    with pytest.raises(ValueError, match="noise"):
        effects(rows)


def test_lift_cells_are_contributions_to_the_paired_success_difference():
    rows = {}
    for s, i in product(SEEDS, SCENE):
        a, b = divmod(SCENE.index(i) % 4, 2)
        rows["V", s, i] = observation(a, a)
        rows["V_SPAVG", s, i] = observation(0, b)
    summary, _, cells = effects(rows)
    direct, = [r for r in summary if r["contrast"] == "S_V" and r["seed"] == r["subset"] == "all"
               and r["metric"] == "success"]
    parts = [r for r in cells if r["seed"] == r["subset"] == "all"]
    assert len(parts) == 4 and all(r["cell_n"] == 15 and r["pairs"] == 60 for r in parts)
    assert sum(r["delta_pp"] for r in parts) == direct["delta_pp"] == 50
    assert direct["left_only"] == direct["neither"] == 30
    assert all(r["status"] == "pending_table3" for r in summary if "_CUR" in r["arms"])
