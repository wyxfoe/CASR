import json

import pytest

from scripts.timeline_fr3_pixels import member
from scripts.timeline_fr3_summary import observability, opportunity
from scripts.timeline_fr3_timing import anchor, indices


def test_timing_target_grid_and_boundary():
    row = dict(start=104, stop=152)
    config = dict(T=4, group=2, d=10, offsets=[-30, -20, -10, 0])
    ids = indices(135, row, config)
    assert ids == [105, 115, 125, 135]
    assert anchor(ids, 135, 135)["target"] == 0
    assert anchor(ids, 135, 135)["second_half"] == 1
    assert anchor(ids, 135, 151) == dict(in_span=0, first_half=0, second_half=0, exact=0,
                                         tactile=0, target=1)
    assert anchor(ids, 135, 104)["tactile"] == 1
    assert anchor(ids, 135, 104)["exact"] == 0
    with pytest.raises(ValueError):
        indices(135, row, dict(config, offsets=[-30, -20, -10, 1]))
    with pytest.raises(ValueError):
        indices(135, dict(row, stop=151), config)
    with pytest.raises(ValueError):
        indices(135, dict(row, start=105), config)
    with pytest.raises(ValueError):
        indices(136, dict(row, stop=153), config)


def test_same_decision_sensitivity_and_late_event():
    e = dict(split="train", episode="ep", event_id="id", primary="1", qualified="1",
             event_type="squeeze", phase="gauze", reference="124", onset="132", confirm="135",
             t="135", readable="1", adjustable="1", adjustable_until="136", next_command="137",
             change_stop="148", strict_confirm="136", strict_t="143", reason="qualified")
    decisions = [127, 135, 143, 151, 159]
    offsets = [-30, -20, -10, 0]
    x = observability(e, decisions, offsets)
    assert json.loads(x["complete_input_t"]) == [135, 143, 151]
    assert x["strict_readable_at_same_t"] == 0
    assert json.loads(x["confirm_in_target_t"]) == [127]
    assert json.loads(x["confirm_in_l4_t"]) == [135]
    assert observability(dict(e, strict_confirm="135"), decisions, offsets)["strict_readable_at_same_t"] == 1
    late = dict(e, t="", readable="0", qualified="0", adjustable="0")
    assert observability(late, [127], offsets)["complete_input_count"] == 0
    with pytest.raises(ValueError):
        observability(dict(e, t="143"), decisions, offsets)


def test_opportunities_unknown_fields_never_produce_history_gain():
    e = dict(qualified="1", task_relevance="supported", position_now="0", position_history="1")
    assert opportunity(e, "position") == "history_only"
    assert opportunity(dict(e, position_now="?"), "position") == "current_unknown"
    assert opportunity(dict(e, task_relevance="unknown"), "position") == "role_unknown"
    assert opportunity(dict(e, position_history="?"), "position") == "history_unknown"
    assert opportunity(dict(e, position_now="1"), "position") == "present_now"
    with pytest.raises(ValueError):
        opportunity(dict(e, qualified="0"), "position")


def test_cache_index_address_guard():
    row = dict(split="val", episode="ep", start=100, stop=200)
    rec = dict(split="val", episode="ep", frame="100", view="cam_front",
               archive="cache/legal/ep.zip", member="cam_front/100.jpg")
    assert member(row, rec) == ("ep", 100, "cam_front")
    for override in (dict(frame="99", member="cam_front/99.jpg"), dict(split="test"),
                     dict(view="cam_high"), dict(archive="another.zip"), dict(member="cam_front/200.jpg")):
        with pytest.raises(ValueError):
            member(row, dict(rec, **override))
