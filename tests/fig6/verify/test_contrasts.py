"""Small algebraic fixtures, separate from every scientific data directory."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from scripts.fig6.verify.common import by_key, reference, safe_child
from scripts.fig6.verify.contrasts import (allowed, balance, describe, distances, interval,
                                           sample, validate_table)
from scripts.fig6.verify.observations import cell
from scripts.fig6.verify.readouts import reductions, solve


def distribution(e, peak=5):
    v = np.zeros(64, dtype=float)
    v[peak], v[39] = e, 1 - e
    return v


def test_mass_and_conditional_movement_are_distinct():
    a, b, c = distribution(.25), distribution(.75), distribution(.25, peak=7)
    assert distances(a, b) == (.5, 0.)
    assert distances(a, c) == (.25, 1.)
    assert distances(a, distribution(0.)) == (.25, None)
    assert distances(a, distribution(1e-15))[1] is None
    assert distances(None, c) == (None, None)
    assert describe(a, None)["target"] is None
    result = describe(a, {"target": 5, "distractor": 6})
    assert (result["E"], result["target_cond"], result["wrist_early"]) == (.25, 1., .75)
    assert describe(distribution(0.), {"target": 5, "distractor": 6})["target_cond"] is None
    with pytest.raises(ValueError):
        describe(a, {"target": 5, "distractor": 5})


def test_sign_of_interaction_and_temporal_identity():
    tr = dict(archive_key="K", scene="1", train_seed="0", source_mode="V")
    x = sample(tr, 48, {"V": distribution(.75), "NF": distribution(.25)}, True, None)
    y = sample(tr, 52, {"V": distribution(.25), "NF": distribution(.5)}, True, None)
    z = sample(tr, 56, {"V": distribution(.75)}, False, None)
    assert x["NF_minus_V_E"] == -.5 and y["NF_minus_V_E"] == .25
    move = interval(x, y)
    assert move["source_E"] == -.5 and move["NF_E"] == .25 and move["NF_minus_V_E"] == .75
    assert interval(x, z)["NF_minus_V_E"] is None
    assert interval(x, z)["source_E"] == 0
    for field, value in (("archive_key", "Q"), ("train_seed", "1"), ("source_mode", "NF"), ("request_t", 48)):
        with pytest.raises(ValueError):
            interval(x, dict(y, **{field: value}))


def test_hierarchy_and_available_denominator():
    def record(scene, seed, change, pair=True):
        return dict(scene=scene, train_seed=seed, NF_minus_V_E=change, paired=pair)
    sample_rows = [record(1, 0, .1), record(1, 0, .3), record(1, 1, 0), record(2, 1, -.4),
                   record(2, 0, .2, False), record(3, 1, None)]
    r = balance(sample_rows, "NF_minus_V_E")
    assert (r["n_tracks"], r["n_groups"], r["n_scenes"]) == (4, 3, 2)
    assert (r["tracks_planned"], r["groups_planned"], r["scenes_planned"]) == (6, 5, 3)
    assert (r["positive"], r["zero"], r["negative"]) == (2, 1, 1)
    assert r["value"] == pytest.approx(-.15)
    assert r["trajectory_mean"] == pytest.approx(0.)
    assert balance(sample_rows[-2:], "NF_minus_V_E")["value"] is None


def test_pair_check_refuses_partial_source_mismatch_or_different_noise():
    common = dict(complete=True, noise_id="0", device="same", revision="same", precision="same", torch="same",
                  archive_key="K", request_t="48", scene="0", train_seed="0", source_mode="V", n_positions=16,
                  common_sha256=dict(rgb="a", state="b", length="c", noise="d"), verified=True)
    v, nf = dict(common, role="self", replay_mode="V", self_verified=True), dict(common, role="cross", replay_mode="NF")
    assert allowed({"V": v, "NF": nf})
    assert not allowed({"V": v})
    assert not allowed({"V": dict(v, complete=False, n_positions=4), "NF": nf})
    for change in (dict(archive_key="K2"), dict(train_seed="2"), dict(self_verified=False), dict(n_positions=4),
                   dict(common_sha256=dict(v["common_sha256"], noise="e")), dict(role="cross")):
        with pytest.raises(ValueError):
            allowed({"V": dict(v, **change), "NF": nf})


def test_data_axis_and_reference_geometry():
    w = np.zeros((20, 8, 16, 64))
    w[:, :, :4, 3] = 1
    w[:1, :, :4, 3] = 0
    w[:1, :, :4, 7] = 1
    w[:, :, 4:, 11] = 1
    out = reductions(w)
    assert out["main"][3] == pytest.approx(.95)
    assert out["tau0"][7] == 1 and out["all16"][11] == .75
    assert set(reductions(w[:, :, :4])) == {"main", "tau0"}
    assert cell([63.99, 192]) == 12 and cell([64, 191.99]) == 9 and cell([128., 63.99]) == 2
    with pytest.raises(ValueError):
        cell([256, 0])


def test_component_tolerance_and_token_divisor():
    raw = {f"m_{name}": np.ones((20, 4, 512), np.float32) for name in ("q", "out")}
    raw["m_k"] = np.ones((1, 64, 512), np.float32)
    raw["m_k"][0, 9] *= 1.125
    raw["m_v"] = np.ones_like(raw["m_k"])
    w, _ = solve(raw, "m", 64, 4)
    assert w.shape == (20, 8, 4, 64) and np.allclose(w[..., 9], np.e / (63 + np.e))
    raw["m_out"][1, 3, 5] = 1.00012
    with pytest.raises(ValueError, match="outside"):
        solve(raw, "m", 64, 4)


def test_bad_table_and_paths(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text("id,value\nA,0\n", encoding="utf-8")
    assert validate_table(path, ("id",), {("A",): {"value": 0}}) == 1
    with pytest.raises(ValueError, match="missing value"):
        validate_table(path, ("id",), {("A",): {"value": None}})
    with pytest.raises(ValueError, match="duplicate"):
        by_key(csv.DictReader(["id\n", "a\n", "a\n"]), "id")
    with pytest.raises(ValueError):
        safe_child(tmp_path, "../other")
    path.with_suffix(".link").symlink_to(path)
    with pytest.raises(ValueError):
        safe_child(tmp_path, "test.link")


def test_reference_identity_and_tampering(tmp_path):
    root = Path(__file__).resolve().parents[3] / "docs/results/fig6_20261230_031417/reference"
    tracks, requests, jobs, weights = reference(root)
    assert (len(tracks), len(requests), len(jobs), len(weights)) == (13, 39, 78, 6)
    for item in root.glob("*.csv"):
        (tmp_path / item.name).write_bytes(item.read_bytes())
    dst = tmp_path / "weights.csv"
    dst.write_bytes(dst.read_bytes().replace(b"NF,1", b"NF,0"))
    with pytest.raises(ValueError, match="frozen"):
        reference(tmp_path)
