import json

import numpy as np
import pytest

from adaptive_audit.stages import read_time, visibility
from adaptive_audit.univtac import metrics, pose


def test_opposite_pad_then_official_success():
    n = 16
    xyz = np.zeros((n+1, 7))
    xyz[:, 3] = 1.
    item = xyz.copy()
    other = xyz.copy()
    other[:, 1] = .1
    item[1:, 1] = .1
    item[1:, 2] = .015
    item[-1, 1] = 0
    z = dict(item=item, orange=xyz, green=other, q=np.zeros((n+1, 9)), target=np.zeros((n, 8)),
             success=np.arange(n+1) == n, predicted=np.zeros((2, 16, 8)))
    z["predicted"][0, 8, 1] = .051
    result = metrics(z, "orange")
    assert result["first_pad"] == "green" and result["first_pad_state"] == 1
    assert result["wrong_then_success"] and not result["strict_all"]
    assert result["first_alarm_t"] == 8 and result["all_mae_mrad"] == 0
    assert result["rewrite8_mrad"] == pytest.approx(51) and result["jump8_mrad"] == 0
    z["success"][1] = True
    with pytest.raises(ValueError, match="pose"):
        metrics(z, "orange")


def test_local_frame_and_orientation():
    pad = np.array([0, 0, 0, np.sqrt(.5), np.sqrt(.5), 0, 0])
    items = np.stack([-pad, pad, pad])
    items[:, 1] = -.015
    items[1, 3:] = [1, 0, 0, 0]
    items[2, 0] = .02
    assert pose(items, pad)[0].tolist() == [True, False, False]


def test_touch_cannot_enter_a_prefix_retroactively():
    z = {"gel_force_w": np.zeros((13, 5, 2, 3, 3))}
    z["gel_force_w"][4:6, :, 0, 1, 0] = 1
    event = dict(read_request_t=8, touch_frame=4, touch_side="left", cap="cap_horizontal", first_touch_tick=16,
                 last_tick=25, confirm_tick=20, image_status="matched", ambiguous=False, touch_confirm_frame=5,
                 read_rgb_indices=json.dumps([8]))
    requests = {i: dict(touch_indices=list(range(i+1)), rgb_indices=[i]) for i in (4, 8)}
    assert read_time(event, z, requests) == 8
    with pytest.raises(ValueError, match="alignment"):
        read_time(dict(event, read_request_t=4, read_rgb_indices="[4]"), z, requests)


def test_history_excludes_selection_and_unknown():
    requests = {t: dict(history_source_indices=[max(0, t-1)]) for t in (0, 4, 8)}
    def annotation(value):
        return dict(agentview=dict(visible=value), wristview=dict(visible=0), either=value)
    evidence = {str(i): annotation(v) for i, v in ((0, 0), (3, -1), (4, 0), (7, 1), (8, 0))}
    def row(t, available, past, seen, unknown):
        return dict(t=t, current=0, hidden_both=True, past=past, visible_past=seen, unknown_past=unknown,
                    history_supplies_position=available, at_or_after_read=t >= 4,
                    displacement_mm=[0.]*len(seen))
    before = dict(requests=2, with_past=1, hidden=2, eligible=0, supported_t=[], uncertain_t=[4],
                  rows=[row(0, None, [], [], []), row(4, None, [3], [], [3])])
    v = dict(status="measured", registration_valid=True, target_slot=1, evidence=evidence,
             before_selection=before, at_selection=row(8, True, [7], [7], []))
    result, _ = visibility({"visibility": v}, requests, np.zeros((9, 3)), 8, 4, 1)
    assert result["history_positive"] == result["history_eligible"] == 0
    assert result["history_unknown"] == 1 and result["history_at_selection"] is True


def test_new_motion_uses_issuing_prefix_and_its_own_contact():
    from adaptive_audit.stages import decision_timing
    stats = dict(selection_target=1, first_touch_tick=41, selection_timing="issued_before_first_touch",
                 selection_after_read=0, tactile_path=1)
    events = [dict(reexploration=1, read_request_t=12, next_motion_request_t=t) for t in (8, 12, None)]
    events.append(dict(reexploration=0))
    decision_timing(events, stats)
    assert stats["early_target"] == 1 and stats["target_given_read"] is None
    assert [e["new_motion_after_read"] for e in events] == [0, 1, -1, None]
    assert stats["new_motion_after_read_den"] == 2 and stats["new_motion_after_read_unknown"] == 1
    decision_timing(events, dict(stats, tactile_path=0))
    assert all(e["new_motion_after_read"] is None for e in events)
