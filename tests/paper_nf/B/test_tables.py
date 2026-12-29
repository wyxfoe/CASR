"""Regression checks use only sealed public summaries, never a simulator or private observations."""

import math
from pathlib import Path

import pytest

from scripts.paper_nf.B.common import ADAPTIVE, KEY, bit, index, read, verify_inputs
from scripts.paper_nf.B.episodes import add_recog, episodes
from scripts.paper_nf.B.fr3 import errors, f1, historical, legacy_controls, rmse
from scripts.paper_nf.B.paired import paired, scene_units
from scripts.paper_nf.B.stages import after_metrics, ratio

RESULTS = Path(__file__).resolve().parents[3] / "docs/results"
PACKET = RESULTS / ADAPTIVE


@pytest.fixture(scope="module")
def contrasts():
    return paired(read(PACKET / "data/episodes.csv"), PACKET)


def test_seal_and_duplicate_rejection(tmp_path):
    verify_inputs(RESULTS)
    with pytest.raises(ValueError, match="duplicate"):
        index([{"seed": 1}, {"seed": 1}], "seed")
    with pytest.raises(ValueError):
        bit("")
    f = tmp_path / "bad.csv"
    f.write_text("no clocks\n")
    with pytest.raises(ValueError, match="invalid object"):
        episodes(PACKET, f)


@pytest.mark.parametrize("queue,expected,seed_delta,both,left,right", [
    ("T1", (15, 5, 5, 7, 3, 40/3, -40/3, 40), [2, 0, 0], (3, 3, 0, 0), (2, 2), (4, 3)),
    ("T2", (45, 15, 10, 27, 8, 40/9, -40/3, 200/9), [-3, 5, 0], (10, 6, 2, 2), (5, 4), (10, 6)),
])
def test_nf_vs_direct(contrasts, queue, expected, seed_delta, both, left, right):
    effects, lifts, scenes = contrasts
    selected = {e["seed"]: e for e in effects if e["queue"] == queue and e["contrast"] == "NF-D"
                and e["metric"] == "success" and e["subset"] == "strict"}
    r = selected["all"]
    fields = "pairs clusters wins ties losses delta_pp ci95_low_pp ci95_high_pp".split()
    assert [r[k] for k in fields] == pytest.approx(expected)
    assert r["strict"] == r["noise_equal"] == r["pairs"] and r["rgb_equal"] == 0
    assert [selected[k]["left_num"]-selected[k]["right_num"] for k in "012"] == seed_delta
    groups = {e["lift"]: e for e in lifts if e["queue"] == queue and e["contrast"] == "NF-D" and e["seed"] == "all"}
    assert sum(e["cell_n"] for e in groups.values()) == r["pairs"]
    assert sum(e["contribution_pp"] for e in groups.values()) == pytest.approx(r["delta_pp"])
    fields = ("both_success", "left_only_success", "right_only_success", "neither_success")
    assert tuple(groups["both"][k] for k in fields) == both
    for title, values in (("left_only", left), ("right_only", right)):
        assert (groups[title]["cell_n"], groups[title][title + "_success"]) == values
    assert sum(e["queue"] == queue and e["contrast"] == "NF-D" for e in scenes) == r["clusters"]


def test_resampling_and_unmatched(contrasts):
    effects, _, _ = contrasts
    assert sum(e["primary"] for e in effects) == 1
    assert next(e for e in effects if e["primary"])["contrast"] == "Full-DPX"
    assert scene_units([dict(scene=0, diff=1), dict(scene=0, diff=-1), dict(scene=1, diff=1)], "diff") == [0, 100]
    strict = [e for e in effects if e["queue"] == "U1" and e["subset"] == "strict"]
    assert strict and all(e["excluded_reset"] == e["planned"] and e["pairs"] == 0 and
                          e["delta_pp"] is None and e["ci95_low_pp"] is None for e in strict)


def test_event_clocks_and_unknowns():
    eps = index(read(PACKET / "data/episodes.csv"), *KEY)
    obj = read(PACKET / "after/object_lifts.csv")
    contacts = read(PACKET / "data/contacts.csv.gz")
    key = ("T2", "9112", "1", "NF")
    clocks = index(obj, *KEY)[key]
    row, event = add_recog(eps[key], [], clocks)
    assert row["read_status"] == "no_confirmed_contact" and event is None
    key = ("T2", "9106", "1", "NF")
    probes = [r for r in contacts if tuple(r[k] for k in KEY) == key]
    row, event = add_recog(eps[key], probes, index(obj, *KEY)[key])
    assert event and row["after_later_request"] >= int(row["first_rejection_confirm_i"])
    assert after_metrics(row)["later_correct"] == 1
    stats = ratio(["0", "1", "-1", ""])
    assert (stats["num"], stats["den"], stats["unknown"], stats["ineligible"]) == (1, 2, 1, 1)
    assert ratio([None])["value"] is None


def test_fr3_cells_and_references():
    models = index(read(PACKET / "data/models.csv"), "task", "mode", "seed")
    splits = index(read(PACKET / "data/data_splits.csv"), "task")
    main, comparisons, axes = f1(RESULTS, models, splits)
    assert len(main) == len(axes) == 64 and all(r["mode"] != "NF" for r in main)
    crossed = [e for e in comparisons if e["metric"] == "joint_rmse_mrad" and
               e["contrast"] == "Full-D" and e["resampling"] == "trajectory_x_seed"]
    assert len(crossed) == 4 and all(e["ci95_low"] < 0 < e["ci95_high"] for e in crossed)
    history = historical(RESULTS, splits)
    assert {e["cohort"] for e in history} == {"time01", "space01", "dit02"}
    assert "Query" in {e["mode"] for e in history} and not any(e["mode"] == "NF" for e in history)
    controls = legacy_controls(RESULTS, splits, history)
    weights = [e["weight_id"] for e in history + controls if e["seed"] != "all"]
    assert len(set(weights)) == len(weights)
    assert len(historical(RESULTS, splits, True)) == len(history) + 32


def test_no_recovered_denominators():
    assert rmse(0.01, 100, 1000) == 10
    for sse, count in ((-1, 5), (0, 0), (math.nan, 2)):
        with pytest.raises(ValueError):
            rmse(sse, count)
    with pytest.raises(ValueError, match="incomplete trajectory"):
        errors([dict(seed="1", episode="4")], 4)


def test_auxiliary_separation():
    from scripts.paper_nf.B.build import auxiliary
    rows = list(auxiliary(RESULTS))
    assert len([r for r in rows if r["version"] == "SIM-13a"]) == 84
    crossed = [r for r in rows if r["version"] == "SIM-13b"]
    assert len(crossed) == 26
    assert all(r["mode"] != "NF" and 0 <= int(r["directional_hits"]) <= 72 for r in crossed)
