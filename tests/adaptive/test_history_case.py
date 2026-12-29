"""Reject mislabeled post-hoc source panels without simulating any motion."""
import pytest

from adaptive_history_case import extract


def source(mode):
    e = dict(mode=mode, seed=1, scene=9106, steps=201, success=False,
             first_touch_tick=244, first_fusion_read_t=None if mode == "V" else 52,
             first_rejection_i=76, first_next_motion_t=120, selection_request_t=152,
             selection_t=154, selection="cap_horizontal", target_lift_i=156, geometry_i=None,
             released_i=None, stable_i=None, first_probe="cap_crosshatch")
    before = dict(t=52, past=list(range(21, 52, 2)), visible_past=[29, 31],
                  current=0, hidden_both=True, history_supplies_position=True,
                  at_or_after_read=None if mode == "V" else True, displacement_mm=[0.002, 0.001])
    v = dict(status="measured", registration_valid=1, before_selection=dict(rows=[before]))
    return dict(episode=e, visibility=v)


@pytest.mark.parametrize("mode", ["V", "NF", "Full", "D", "DPX"])
def test_common_request_before_selection(mode):
    sample = source(mode)
    result = extract(mode, sample)
    assert result["latest_visible_displacement_mm"] == 0.001
    assert result["first_fusion_read_t"] == (None if mode == "V" else 52)
    assert result["success"] is False


@pytest.mark.parametrize("change", [dict(visible_past=[29]), dict(past=[31, 52]), dict(current=1),
                                    dict(t=56), dict(at_or_after_read=False)])
def test_no_common_evidence(change):
    sample = source("D")
    sample["visibility"]["before_selection"]["rows"][0].update(change)
    with pytest.raises(ValueError):
        extract("D", sample)


@pytest.mark.parametrize("change", [dict(scene=9105), dict(first_fusion_read_t=56),
                                    dict(selection_request_t=52), dict(first_probe="cap_smooth")])
def test_no_wrong_clock_or_different_initial_probe(change):
    sample = source("Full")
    sample["episode"].update(change)
    with pytest.raises(ValueError):
        extract("Full", sample)
