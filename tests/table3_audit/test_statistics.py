"""Hand-counted cases plus an independent bootstrap over an explicit scene x seed matrix."""
import shutil
from itertools import product

import numpy as np
import pytest

from scripts.table3.audit.common import KEYS, METRICS, NAMES, SCENES, SEEDS, index
from scripts.table3.audit.latex import check_width, render
from scripts.table3.audit.statistics import POSE, paired, totals


def toy():
    examples = {}
    for mode, seed, scene in KEYS:
        pos = SCENES.index(scene)
        common = {k: str(scene) for k in POSE}
        value = {"V": pos < 5, "V_CUR": pos >= 5, "NF": seed == 1 or pos % 4 == 0,
                 "NF_CUR": pos % 3 == 0, "NF_SHARED": seed != 0, "NF_POST": False}[mode]
        examples[mode, seed, scene] = dict(common, success=int(value), correct_lift=int(not value))
    return examples


def lookup(records):
    return index(records, ("contrast", "metric", "subset", "seed"))


def test_order_pooling_and_coverage():
    data = toy()
    row = totals(data, "V")
    assert row["success_pct"] == "25.0" and row["correct_lift_pct"] == "75.0"
    assert totals(data, "NF", 0)["success_num"] == 5
    assert totals(data, "NF", 1)["success_num"] == 20
    assert totals(data, "NF", 2)["success_num"] == 5
    data["V", 1, 9001]["correct_lift"] = None
    row = totals(data, "V")
    assert row["correct_lift_pct"] is None and row["correct_lift_den"] == 59
    assert row["success_pct"] == "25.0"
    del data["V", 0, 9000]
    row = totals(data, "V")
    assert row["success_pct"] is None and row["correct_lift_unknown"] == 2
    assert row["missing"] == 1 and row["success_num"] == 14
    assert totals({}, "V")["success_num"] is None
    data["V", 1, 9002]["success"] = 2
    with pytest.raises(ValueError, match="invalid success"):
        totals(data, "V")


def test_shared_scene_draws_all_directions_and_nested_interaction(monkeypatch):
    data = toy()
    sample = np.random.default_rng(20261230).choice(20, size=(10000, 20), replace=True)
    real = np.random.default_rng
    seeds = []

    def spy(seed):
        seeds.append(seed)
        return real(seed)

    monkeypatch.setattr(np.random, "default_rng", spy)
    rows, issues = paired(data)
    assert not issues and len(rows) == 80 and seeds == [20261230]
    assert {r["indices_sha256"] for r in rows} == {
        "0584efab83399ba8e2a1ea1bb31007ddf8cba9a1f43c4b96a553adca16be2031"}
    for metric in METRICS:
        a, b, c, d, e, f = (
            np.array([[data[m, s, i][metric] for s in SEEDS] for i in SCENES])
            for m in ("V", "V_CUR", "NF", "NF_CUR", "NF_SHARED", "NF_POST"))
        expected = {"V-V_CUR": a-b, "NF-NF_CUR": c-d, "(NF-NF_CUR)-(V-V_CUR)": c-d-a+b,
                    "NF-NF_SHARED": c-e, "NF-NF_POST": c-f}
        for contrast, matrix in expected.items():
            for seed in ("all", *SEEDS):
                x = matrix if seed == "all" else matrix[:, seed:seed+1]
                row = lookup(rows)[contrast, metric, "all", seed]
                assert row["pairs"] == x.size and row["clusters"] == 20
                assert row["delta_pp"] == pytest.approx(100 * x.mean())
                lo, hi = np.quantile(100 * x[sample].mean((1, 2)), [.025, .975])
                assert row["ci95_low_pp"] == pytest.approx(lo)
                assert row["ci95_high_pp"] == pytest.approx(hi)
                signs = tuple(row[k] for k in ("wins", "ties", "losses"))
                if contrast.startswith("("):
                    assert signs == (None, None, None)
                else:
                    assert signs == ((x > 0).sum(), (x == 0).sum(), (x < 0).sum())


def test_intersection_partial_coverage_and_strict_mismatches():
    data = toy()
    del data["NF_CUR", 1, 9000]
    data["V_CUR", 1, 9001]["success"] = None
    data["V_CUR", 2, 9104][POSE[2]] = "different"
    data["NF", 0, 9100].pop(POSE[1])
    rows, reasons = paired(data)
    both = "(NF-NF_CUR)-(V-V_CUR)"
    summary = lookup(rows)
    assert (both, 0, 9100, "unknown_pose") in reasons
    assert (both, 2, 9104, "reset_destination") in reasons
    for metric, n in (("correct_lift", 59), ("success", 58)):
        main = summary[both, metric, "all", "all"]
        strict = summary[both, metric, "strict", "all"]
        assert main["pairs"] == n and main["status"] == "exploratory"
        assert strict["pairs"] == main["strict_pairs"] == n-2
        assert summary["NF-NF_CUR", metric, "all", "all"]["pairs"] == 59
    assert summary["V-V_CUR", "correct_lift", "all", "all"]["status"] == "complete"
    assert summary["V-V_CUR", "success", "all", 1]["pairs"] == 19


def test_sparse_data_do_not_impute_or_invent_zero_pair_results():
    data = toy()
    one = {k: data[k] for k in product(("V", "V_CUR"), (0,), (9000,))}
    lookup_rows = lookup(paired(one)[0])
    single = lookup_rows["V-V_CUR", "success", "all", "all"]
    assert single["pairs"] == single["clusters"] == 1
    assert single["delta_pp"] == single["ci95_low_pp"] == single["ci95_high_pp"] == 100
    assert 0 < single["valid_draws"] < 10000
    empty = lookup_rows["NF-NF_CUR", "success", "all", "all"]
    assert empty["valid_draws"] == empty["pairs"] == 0
    assert empty["delta_pp"] is empty["ci95_low_pp"] is empty["wins"] is None
    assert empty["status"] == "unavailable"


def test_paper_format_and_partial_cells():
    data = toy()
    table = [totals(data, m) for m in NAMES]
    tex = render(table)
    assert r"\begin{table}" in tex and r"\begin{table*}" not in tex
    assert all(tex.count(x) == 1 for x in (r"\toprule", r"\midrule", r"\bottomrule"))
    assert r"Correct Lift (\%)" in tex and r"Task Success (\%)" in tex
    assert "20 development scenes" in tex and "3 training seeds" in tex
    assert "T1" not in tex and "T2" not in tex and "---" not in tex
    assert [v.partition(" & ")[0] for v in tex.splitlines() if v.startswith(("Vision", "CASR"))] == [
        "Vision-Current", "Vision", "CASR-Current", "CASR w/ Shared Query",
        "CASR w/ Post-Retrieval Fusion", "CASR (Ours)"]
    table[0]["correct_lift_pct"] = None
    assert "Vision-Current & --- & 75.0" in render(table)
    assert "incomplete" in render(table)


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="requires pdflatex with booktabs")
def test_single_column_overflow_detector():
    tex = render([totals(toy(), m) for m in NAMES])
    assert check_width(tex, 234) == 234
    with pytest.raises(ValueError, match="overflow"):
        check_width(tex, 175)
