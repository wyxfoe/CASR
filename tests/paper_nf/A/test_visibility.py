"""Current ACT inputs, uncertain views and exact issuing clocks, without running a policy."""
import numpy as np
import pytest

from paper_nf.A import visibility as vis


@pytest.mark.parametrize("left,right,either", [(1, -1, 1), (-1, 1, 1), (0, 0, 0), (0, -1, -1), (-1, -1, -1)])
def test_dual_camera_current_only(monkeypatch, left, right, either):
    views = {k: np.zeros((1, 1), np.uint8) for k in vis.CAMERAS + vis.PADS}
    record = {k: {"position_s2": (x, x, x, "cue")} for k, x in zip(vis.CAMERAS, (left, right))}
    monkeypatch.setattr(vis, "classify_frame", lambda fk, t, images, displaced: record)
    request = dict(rgb_indices=[0], touch_indices=[0], input_sha256={k: vis.sha_array(v[0]) for k, v in views.items()})
    out = vis.measure({}, 2, views, 0, request)
    assert out["current"] == either and out["hidden_both"] == int(either == 0)
    assert out["current_label"] == vis.LABELS[either]
    with pytest.raises(ValueError, match="current-only"):
        vis.measure({}, 2, views, 0, dict(request, history_source_indices=[0]))
    views["gsmini_left"][0] = 1
    with pytest.raises(ValueError, match="sensor mismatch"):
        vis.measure({}, 2, views, 0, request)


def metrics(**values):
    m = dict(selection="none", selection_t=None, selection_request_t=None, first_fusion_read_t=None,
             first_touch_tick=None, first_next_motion_request_t=None, first_rejection_confirm_i=None)
    return dict(m, **values)


def test_unselected_and_terminal_partial_prefix():
    r = vis.align(8, dict(executed=1, prediction_sha256="hash"), metrics(), [])
    assert (r["action_start"], r["action_end_exclusive"], r["phase"]) == (8, 9, "no_clear_selection")
    assert r["at_or_after_read"] is r["history_supplies_position"] is None
    assert r["history_source_indices"] == "[]" and not r["has_history"]
    assert not r["at_turn"] and r["next_motion_request_t"] is None


@pytest.mark.parametrize("new", [0, 1])
def test_real_turn_uses_issuing_request_not_confirmation_or_following_request(monkeypatch, new):
    m = metrics(selection="cap_horizontal", selection_t=5, selection_request_t=4, first_touch_tick=2,
                first_fusion_read_t=4, first_next_motion_request_t=0, first_rejection_confirm_i=1)
    event = dict(event=1, cap="cap_plain", next_cap="cap_horizontal", read_request_t=4,
                 touch_side="right", same_pad_active_at_request=0, rejection=1, reexploration=new,
                 next_motion_t=2, next_motion_request_t=0)
    req = dict(executed=4, prediction_sha256="hash")
    rows = [dict(queue="T2", mode="act_tactile", seed=2, scene=9101, current=-1,
                 **vis.align(t, req, m, [event])) for t in (0, 4)]
    turn, choose = rows
    assert turn["turn_new"] == str(new) and turn["at_turn"] == turn["at_first_turn"] == 1
    assert turn["phase"] == "before_selection" and not turn["at_or_after_read"]
    assert choose["phase"] == "at_selection" and choose["at_first_read"] and not choose["at_turn"]
    assert choose["same_pad_active_at_request"] == "0"
    with pytest.raises(ValueError, match="invalid turn"):
        vis.align(0, req, m, [dict(event, next_motion_t=4)])
    monkeypatch.setattr(vis, "tcp", lambda z: dict(sent=np.ones((8, 3)), actual=np.zeros((9, 3))))
    z = {k: np.zeros((8, 8)) for k in ("raw_targets", "applied_targets", "controller_command", "finger_processed")}
    actions = list(vis.actions(z, rows, [event]))
    assert [(a["request_t"], a["action_t"]) for a in actions if a["turn_event"]] == [(0, 2)]
    assert [(a["request_t"], a["action_t"]) for a in actions if a["selection_action"]] == [(4, 5)]
    assert [a["action_t"] for a in actions if a["at_first_read"]] == [4, 5, 6, 7]
    assert vis.counts(rows) == dict(requests=2, visible=0, hidden=0, unknown=2)
