"""Trajectory-only fixtures with exact times, no network or simulator."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from campaign_shared import SCENES
from s3_campaign_contract import LABELS, PAD
from s3_eval_metrics import chronology, contact, direction, episode, first_pad, group, latency, pairs, tracking
from uni_eval_metrics import geometry, motion


def roll():
    n = 17
    base = np.array([0., 0., .065, 1., 0., 0., 0.])
    def pad(y):
        return np.tile([0., y, 0., 1., 0., 0., 0.], (n+1, 1))
    item = np.tile(base, (n+1, 1))
    item[5] = [0., -.08, .035, 1., 0., 0., 0.]
    item[6] = [0., 0., .015, 1., 0., 0., 0.]
    item[7] = [0., -.08, .015, 0., 1., 0., 0.]
    item[8] = [0., .08, .015, 1., 0., 0., 0.]
    item[-1] = [0., -.08, .015, 1., 0., 0., 0.]
    return dict(item=item, ee=item.copy(), orange=pad(-.08), green=pad(.08),
                q=np.zeros((n+1, 9)), target=np.zeros((n, 8)), predicted=np.zeros((3, 16, 8)),
                worker_ms=np.array([155., 140., 170.]), success=np.arange(n+1) == n)


def row():
    return dict(mode="query", scene=8801, choice="rough", goal="orange", run_id="test",
                job_id="s3_query", attempt="01", historical=False, schema="S3", variant="native",
                train_seed=0, success=1, reason="success", steps=17, stage="success", trace_sha256="d",
                result_sha256="a", checkpoint_sha256="e", first_other_pose_state=8, strict_second=1,
                strict_all=1, second_rewrite_mrad=0., second_cmd_jump_mrad=0., second_block_mae_mrad=0.,
                all_mae_mrad=0., max_rewrite_mrad=0., peak_jump_mrad=0., peak_post_step_mae_mrad=0.,
                recovery_after_alarm_t=None, next_alarm_t=None)


def test_wrong_first_and_official_success_with_independent_xy_and_post_state():
    z, r = roll(), row()
    g = geometry(z, "orange")
    assert first_pad(g, "orange", xy=True) == ("orange", 5)
    assert not g["goal_ok"][:17].any()
    assert first_pad(g, "orange") == ("green", 8)
    requests = [dict(t=t, mode="query", scene=8801, compute_ms=97., worker_ms=w)
                for t, w in zip((0, 8, 16), z["worker_ms"])]
    observed, curve = episode(r, z, np.ones((18, 2)), requests)
    assert observed["first_pad"] == "green" and observed["first_correct"] == 0
    assert observed["wrong_then_success"] == observed["joint"] == 1
    assert observed["first_goal"] == 17 and observed["first_other"] == 8
    assert observed["axis8"] == -80 and observed["delta2"] == 80
    assert len(curve) == 18 and curve[0]["command_t"] is None
    assert curve[9]["command_t"] == 8 and curve[9]["rewrite_mrad"] == 0
    assert curve[8]["rewrite_mrad"] is None and curve[-1]["command_t"] == 16
    assert observed["bilateral_until_hit"] == 1
    events = {x["state"]: x for x in chronology(observed, curve)}
    assert "post_max_rewrite_t" in events[9]["events"] and events[9]["command_t"] == 8
    assert "first_pad_state" in events[8]["events"] and "first_goal" in events[17]["events"]
    assert observed["rtt_max_t"] == 16 and observed["rtt_max_scene"] == 8801
    assert observed["rtt_over_window"] == 3 and observed["compute_over_window"] == 0
    with pytest.raises(ValueError):
        episode(r, z, None, requests[::-1])


def test_direction_crossing_and_early_turn_are_different():
    a = np.array([0., 2., 2., 1., -.5, .1, .5, .6, .9, -2.9, -4., -7., -8., -9., -10., -11., -10.81])
    d = direction(a)
    assert d["first_increment_reversal"] == 3 and d["first_origin_crossing"] == 4
    assert d["first_positive_after_negative"] == 5 and d["first_opposite_after8"] == 9
    assert d["axis8"] == .9 and d["delta2"] == pytest.approx(-11.71)
    assert direction(np.zeros(7))["axis8"] is None and direction(a[:10])["delta2"] is None


def test_missing_pressure_and_no_hit_are_distinct():
    z = roll()
    z["item"][:] = z["item"][0]
    assert first_pad(geometry(z, "orange"), "orange") == ("none", None)
    d = np.arange(18, dtype="f")
    r = contact(None, d, None)
    assert r["bilateral_fraction"] is None and r["grasp_status"] == "unknown" and r["max_drift_mm"] == 17
    press = np.ones((18, 2))
    press[7, 1] = 0
    press[15:] = 0
    r = contact(press, d, 5)
    assert r["first_loss_bilateral"] == 7 and r["first_both_zero"] == 15
    assert r["bilateral_until_hit"] == 1 and r["both_zero_states"] == "15-17"


@pytest.mark.parametrize("pad,successes,expected", [("green", 2, .5), ("orange", 3, .5), ("none", 0, 0.)])
def test_constant_color_baselines_and_missing_guard(pad, successes, expected):
    records = []
    for scene in SCENES:
        label = LABELS[scene]
        ok = int(PAD[label] == pad)
        records.append(dict(mode="vision", scene=scene, choice=label, goal=PAD[label], first_pad=pad,
                            first_correct=ok, success=ok, strict_second=1, strict_all=1, joint=ok,
                            wrong_then_success=0, first16_mae=.4, all_mae=.1, rewrite8=3., jump8=4., block2_mae=.5))
    summary, classes = group(records)
    assert summary["success"] == successes and summary["first_correct"] == successes
    assert summary["balanced_first"] == summary["balanced_success"] == expected
    assert classes[0][pad] == 3 and classes[1][pad] == 2 and summary[pad] == 5
    for bad in (records[:4], records + records[:1], records[:-1] + records[:1]):
        with pytest.raises(ValueError):
            group(bad)
    with pytest.raises(ValueError):
        pairs(records, {})


def test_replanning_thresholds_and_worst_indices():
    z, r = roll(), row()
    z["predicted"][0, 8, 3] = -.020
    z["predicted"][1, 8, 3] = -.050
    z["target"][8, 1] = .025
    z["q"][9, 1] = .025
    r.update(second_rewrite_mrad=20., second_cmd_jump_mrad=25., max_rewrite_mrad=50., peak_jump_mrad=25.)
    a = tracking(z, r, motion(z))
    assert a["strict_second"] == a["strict_all"] == 1
    assert a["max_rewrite_t"] == 16 and a["rewrite_axis"] == 4
    assert a["max_jump_t"] == 8 and a["jump_axis"] == 2
    z["predicted"][1, 8, 3] -= .001
    r.update(strict_all=0, max_rewrite_mrad=51.)
    b = tracking(z, r, motion(z))
    assert b["strict_second"] == 1 and b["joint"] == 0 and b["first_alarm_t"] == 16
    with pytest.raises(ValueError):
        latency([dict(compute_ms=0., worker_ms=10.)])


def test_outlying_rtt_remains_in_denominator():
    requests = [dict(scene=8801, t=t, worker_ms=177., compute_ms=94.) for t in (0, 8, 16)]
    requests[0]["worker_ms"] = 29776.
    r = latency(requests)
    assert r["rtt_max_t"] == 0 and r["rtt_max_ms"] == 29776.
    assert r["rtt_p50_ms"] == 177. and r["rtt_p95_ms"] > 26000
    assert r["requests"] == r["rtt_over_window"] == 3 and r["compute_over_window"] == 0


def test_video_index_separates_first_hit_from_success_and_keeps_non_hits(tmp_path):
    from s3_eval_report import video_index
    path = tmp_path / "video_index.md"
    entry = dict(mode="vision", historical=True, first_pad="green", first_pad_state=8, scene=8801,
                 success=1, terminal_state=17, frames=18, path="/a b/c.mp4")
    missing = dict(entry, mode="query", historical=False, first_pad="none", first_pad_state=None, success=0)
    video_index(path, [entry, missing])
    md = path.read_text()
    assert "Vision（历史）|8801|绿 8|是|17|18|[MP4](</a b/c.mp4>)" in md
    assert "Query|8801|均未达|否|17|18|" in md
    with pytest.raises(FileExistsError):
        video_index(path, [entry])
