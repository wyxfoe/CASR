"""Fixed denominators, pairing direction and missing-data semantics."""
import csv
import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recog07_freeze_report_archive import EPISODES, Key
from recog07_freeze_report_events import count_events
from recog07_freeze_report_tables import episode_rows, paired, summary_for, table_data


def fake(key, success=False, events=()):
    return dict(episode=dict(**key.fields(), status="completed", consumed=True, official_valid=True,
                             success=success, steps=100, events_known=True, probes=len(events),
                             selection="none", selection_target=None, first_probe="none",
                             first_probe_target=None, correct_lift=0, placement=None, continuous=1,
                             arm_mae_mrad=key.scene-9000, finger_mae_mm=1., opening_mae_mm=2.,
                             **count_events(events)), gaps=[], events=events)


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def test_no_receipts_never_imputes_outcomes():
    tables = table_data({})
    episodes, summary = rows(tables["per_episode.csv"]), rows(tables["summary.csv"])
    assert len(episodes) == 30 and all(not r["success"] and not r["consumed"] for r in episodes)
    assert len(summary) == 6 and all(r["official_pct"] == "N/A" for r in summary)
    assert all(int(r["consumption_unknown"]) == int(r["unobserved_event_episodes"]) == 5
               for r in summary)
    assert len(rows(tables["paired_by_scene.csv"])) == 25 and len(rows(tables["deltas.csv"])) == 6
    assert all(r["common_delta_pp"] == r["complete_delta_pp"] == "N/A"
               for r in rows(tables["deltas.csv"]))
    assert rows(tables["stage_events.csv"]) == []


def test_reversal_and_difference_in_differences():
    wins = {("R4", "query"): {9000, 9001}, ("L16", "query"): {9001, 9002, 9004},
            ("R4", "parallel"): {9000, 9002, 9003}, ("L16", "parallel"): {9001}}
    records = {k: fake(k, k.scene in wins.get((k.window, k.mode), set())) for k in EPISODES}
    pairs, deltas = paired(episode_rows(records), records)
    assert [d["complete_delta_pp"] for d in deltas] == [0., -40., 20., -20., 40., 60.]
    assert [r["outcome"] for r in pairs if r["contrast"] == "L16-R4/query"] == [
        "loss", "both_succeed", "win", "both_fail", "win"]
    del records[Key("R4", "query", 9001)]
    del records[Key("L16", "parallel", 9004)]
    pairs, deltas = paired(episode_rows(records), records)
    assert deltas[-1]["complete_delta_pp"] == "N/A"
    assert deltas[-1]["common_n"] == 3 and deltas[-1]["common_scenes"] == "9000|9002|9003"
    assert deltas[-1]["common_delta_pp"] == pytest.approx(100)
    assert deltas[2]["common_delta_pp"] == 25.


def test_unconditional_and_conditional_counts():
    m = Key("R4", "vision")
    keys = [k for k in EPISODES if k.model == m]
    records = {k: fake(k) for k in keys}
    events = [dict(rejection=1, reexploration=0, repeated=None),
              dict(rejection=0, reexploration=None, repeated=1),
              dict(rejection=-1, reexploration=None, repeated=-1)]
    records[keys[0]] = fake(keys[0], events=events)
    records[keys[0]]["episode"].update(selection_target=0, selection="cap_smooth",
                                       correct_lift=1, placement=0)
    records[keys[1]]["episode"].update(selection_target=-1, selection="unknown")
    group = summary_for(m, episode_rows(records))
    assert group["rejection_num"] == 1 and group["rejection_den"] == 2 and group["rejection_unknown"] == 1
    assert group["reexploration_den"] == 1 and group["reexploration_pct"] == 0.
    assert group["selection_target_den"] == 1 and group["no_selection"] == 3
    assert group["selection_target_unknown"] == 1 and group["repeated_unknown"] == 1
    assert group["correct_lift_den"] == 5 and group["placement_den"] == 1
    assert group["arm_mae_mrad_median"] == 2 and group["continuous_pct"] == 100
    assert group["official_pct"] == 0. and group["success_pct_full5"] == 0.
    assert len(rows(table_data(records)["stage_events.csv"])) == 3
    records[keys[0]]["episode"]["rejection_num"] = 2
    with pytest.raises(ValueError, match="totals"):
        episode_rows(records)


def test_consumption_and_incomplete_official_denominator():
    key = Key("L16", "query", 9004)
    interrupt = Key("L16", "query", 9003)
    records = {key: fake(key, True), interrupt: fake(interrupt)}
    records[interrupt]["episode"] = dict(**interrupt.fields(), status="failed", consumed=True,
                                          official_valid=False, success=None, events_known=False)
    group = summary_for(key.model, episode_rows(records))
    assert group["official_pct"] == 100. and group["official_den"] == 1
    assert group["consumed_confirmed"] == 2 and group["official_unknown"] == 4
    assert group["success_pct_full5"] == "N/A"
    assert group["unobserved_event_episodes"] == 4 and group["reexploration_pct"] == "N/A"
    records[interrupt]["episode"]["success"] = False
    with pytest.raises(ValueError, match="null"):
        episode_rows(records)
