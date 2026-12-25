"""Fast checks of the versioned C tables. No run archive or external connection is used."""
from collections import Counter
import csv
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[1]/"docs/results/uni_20261225_083247/c"
FM = {"parallel", "query", "vision", "hybrid"}


def table(name):
    with (DOC/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def test_regular_budget_and_no_timing_backfill():
    regular = table("per_episode")
    extra = table("diagnostic")
    assert len(regular) == 196 and all(x["group"] == "nominal" for x in regular)
    assert sum(int(x["success"]) for x in regular) == 52
    assert Counter(x["group"] for x in extra) == {"diagnostic_repeat": 12, "expert": 4}
    assert len({tuple(x[k] for k in ("group", "task", "policy", "scene")) for x in regular+extra}) == 212
    sparse = [x for x in regular if x["coverage"] == "sparse"]
    assert Counter(x["task"] for x in sparse) == {"precision/04": 25, "dynamic/00": 25}
    for x in sparse:
        assert x["final_radial_mm"] and x["final_axial_mm"] and x["event"] == "unknown_terminal_only"
        assert not any(x[k] for k in ("cue_s", "event_s", "raw_diff10_t", "near_t", "trajectory_sha256", "video"))
    usable = [x for x in regular if x["coverage"] == "trajectory" and x["success"] == "0"]
    assert Counter(x["reference_scope"] for x in usable) == {"same_scene": 70, "other_scene": 24}
    assert all(0 <= float(x["cue_s"]) <= float(x["event_s"]) <= float(x["duration_s"])+1e-6 for x in usable)
    assert sum(int(r["n"]) for r in table("stages")) == 196
    looks = [x for x in table("preset_counts") if x["level"] == "look"]
    assert len(looks) == 12 and sum(int(x["n"]) for x in looks) == 240
    assert sum(int(x["success"]) for x in looks) == 56


def test_contact_loss_definition_can_change_the_order():
    w = {r["scene"]: r for r in table("per_episode") if r["task"] == "weight_classification"
         and r["policy"] == "query" and r["stage"] == "lost_contact_outside_plate"}
    assert set(w) == {"7804", "7801", "7807"}
    for scene, row in w.items():
        command, measured, empty, drift, loss = [float(row[k]) for k in
            ("open_050_s", "observed_open_s", "first_both_empty_s", "drift_3_s", "both_off_s")]
        assert command < measured < empty
        if scene == "7804":
            assert empty < drift < loss
        else:
            assert empty == loss < drift
    assert w["7807"]["control_same_cue_n"] == "1"


@pytest.mark.parametrize("task,counts", [("recog/03", [19, 5, 2, 1]), ("recog/07", [20, 19, 11, 5])])
def test_recognition_gates_and_tipped_cap(task, counts):
    episodes = [x for x in table("per_episode") if x["task"] == task and x["policy"] in FM]
    assert len(episodes) == 20
    assert [sum(bool(r["first_touch_s"]) for r in episodes), sum(bool(r["first_lift_s"]) for r in episodes),
            sum(r["first_lifted"] == "cap_horizontal" for r in episodes),
            sum(int(r["success"]) for r in episodes)] == counts
    if task == "recog/03":
        blocked = [x for x in episodes if x["stage"] == "contact_no_lift"]
        assert len(blocked) == 14 and sum(bool(x["bilateral_gel_s"]) for x in blocked) == 11
        assert all(not x["pull_sent_s"] and float(x["max_bottom_rise_mm"]) < 1.6 for x in blocked)
    else:
        hybrid, = [x for x in episodes if x["policy"] == "hybrid" and x["scene"] == "9000"]
        assert float(hybrid["max_rise_mm"]) > 20 and float(hybrid["max_bottom_rise_mm"]) < .5
        q, = [x for x in episodes if x["policy"] == "query" and x["scene"] == "9003"]
        assert float(q["target_xy_min_mm"]) < 2 and not q["goal_geometry_s"]


def test_matched_depth_and_dynamic_event_order():
    levels = {x["policy"]: x for x in table("align") if x["scene"] == "9000" and x["depth_mm"] == "50"}
    q, expert = levels["query"], levels["expert"]
    assert abs(float(q["time_s"])-float(expert["time_s"])) < .003
    assert float(q["radial_mm"])-float(expert["radial_mm"]) > 12
    dyn = [x for x in table("diagnostic") if x["task"] == "dynamic/00" and x["policy"] in FM]
    assert len(dyn) == 4
    for x in dyn:
        t = [int(x[k]) for k in ("raw_diff10_t", "plug_diff10_t", "rewrite_gt50_t", "local3_t",
                                 "first_finger_oor_t", "first_no_load_t")]
        assert all(a < b for a, b in zip(t, t[1:]))
    pi = [x for x in table("per_episode") if x["task"] == "dynamic/00" and x["policy"] == "pi05"]
    assert len(pi) == 5 and all(x["clip_n"] == x["arm_clip_n"] == x["success"] == "0" for x in pi)
