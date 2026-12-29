"""No simulated episodes. Check the NF audit's eligibility, timing and statistics contracts."""
from itertools import product
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from paper_nf.B.common import NA
from paper_nf.master import external
from paper_nf.master.act_clocks import validate_request
from paper_nf.master.ledger import ACT, DP, FAMILY, SCENES, TM, UNI, coverage, population
from paper_nf.master.tables import rgb_table


def test_scene_namespace():
    keys = list(population())
    assert len(keys) == len(set(keys)) == 810
    assert sum(m in FAMILY for _, m, _, _ in keys) == 150
    assert not any(m == "DPX" and q == "U1" for q, m, _, _ in keys)
    assert {(q, scene) for q, _, _, scene in keys} == {
        (q, str(t)) for q, scenes in SCENES.items() for t in scenes}


def test_missing_native_weights_are_not_failures():
    rows = [dict(queue="T1", task=TM, policy=DP, seed=str(seed), scene=scene, source="missing_weight",
                 final=0, status="missing_weight") for seed, scene in product(range(3), range(9000, 9005))]
    summary = list(coverage(rows))[0]
    assert summary["missing_weight"] == 15 and summary["valid"] == 0
    assert summary["success"] == summary["timeouts"] == NA


def test_act_live_prefix_and_actual_touch_index():
    e = dict(book="T", seed="0", scene="9100", queue="T2", steps=9, first_read_request_t="4",
             selection_request_t="8")
    r = dict(e, prediction_sha256="a"*64, t="8", executed="1", latency_ms="12", roundtrip_ms="14")
    v = dict(r, rgb_indices="[8]", touch_indices="[8]", has_history="0", history_source_indices="[]",
             history_supplies_position="", mode="act_tactile", current="1", at_selection="1")
    validate_request(r, v, e, 8)
    for name, val in [("prediction_sha256", "b"*64), ("executed", "4"), ("t", "9"),
                      ("touch_indices", "[7]"), ("at_selection", "0"), ("has_history", "1")]:
        with pytest.raises(ValueError):
            validate_request(r, {**v, name: val}, e, 8)
    with pytest.raises(ValueError, match="clock"):
        validate_request(dict(r, roundtrip_ms=1), v, e, 8)


def uni(s, choice, first, success):
    return dict(queue="U1", task=UNI, mode=ACT, seed="0", scene=str(s), success=success, choice=choice,
                strict_all=1, strict_second=1, first_correct=first, all_mae_mrad="1.2", model_version="old")


def test_balanced_first_arrival_differs_from_success():
    group = [uni(i, c, int(c == "rough"), 1) for i, c in
             enumerate(("rough", "plain", "rough", "rough", "plain"), start=8800)]
    main, stages = external.summaries(group)
    row, = external.single_seed(main, stages)
    assert row["balanced_success"] == 1 and row["balanced_first_correct"] == .5
    assert row["seeds"] == 1 and row["success_den"] == 5 and row["rough_first_correct"] == "3/3"
    with pytest.raises(ValueError, match="class"):
        external.summaries(group[:1])


def test_nominal_reset_is_not_physical_or_sensor_matching():
    r = dict(book="U", queue="U1", seed="0", scene="8800", external=ACT, physical="0",
             agent_equal="", wrist_equal="", left_equal="", right_equal="",
             joints_arm_mrad=".4", joints_finger_mm="0", item_mm="0", item_quat="0", orange_mm="0",
             orange_quat="0", green_mm="0", green_quat="0")
    ext = [dict(uni(8800, "rough", 1, 1), book="U", source="reuse")]
    modes = ("NF", "D", "V", "Full")
    reference = [dict(ext[0], mode=m, success="0") for m in modes]
    pairs = [dict(r, internal=m) for m in modes]
    contrasts = list(external.paired(ext, reference, pairs))
    for c in contrasts:
        assert c["pairs"] == (1 if c["subset"] == "all" else 0)
        assert c["rgb_equal"] == c["touch_equal"] == c["noise_equal"] == NA
        assert c["first_sensor_den"] == 0
        if c["subset"] == "strict":
            assert c["delta_pp"] is None and c["excluded_reset"] == 1
    pairs[0]["physical"] = "1"
    with pytest.raises(ValueError, match="physical"):
        list(external.paired(ext, reference, pairs))


def test_rgb_cannot_fill_an_external_vt_key():
    rows = [dict(queue=q, mode=m, scene=s, seed="0", success="1")
            for q, m, s in product(("U1", "T1"), ("ACT-RGB", "DP-RGB"), range(5))]
    assert len(list(rgb_table(rows))) == 4
    rows[0]["mode"] = DP
    with pytest.raises(ValueError):
        list(rgb_table(rows))
