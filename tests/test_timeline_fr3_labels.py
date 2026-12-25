import pytest

from scripts.timeline_fr3_labels import any_seen, enrich, expand
from scripts.timeline_fr3_local import union
from scripts.timeline_fr3_roles import compare


def test_ambiguous_not_missing():
    assert any_seen(["0", "?"]) == "?"
    assert any_seen([]) == "?"
    assert any_seen(["0", "0"]) == "0"
    assert any_seen(["?", "1"]) == "1"
    assert compare("stand", "gauze") == ("other_region", "unknown")
    assert compare("gauze", "unknown") == ("unresolved", "unknown")


def test_all_intervals_required():
    c = dict(tag="test", event_id="ep_1", episode="ep", start=50, family="stand")
    r = dict(tag=c["tag"], event_id=c["event_id"], begin=0, end=32,
             front_raw="A", front_policy="T", high_raw="P", high_policy="P")
    with pytest.raises(ValueError):
        expand([dict(r, begin=1)], c)
    with pytest.raises(ValueError):
        expand([r, r], c)
    obs = expand([r], c)
    assert len(obs) == 32*2*2
    assert obs["ep", 50, "cam_front", "stand_alignment"] == ("1", "?")
    assert obs["ep", 81, "cam_high", "stand_position"] == ("1", "1")
    e = dict(episode="ep", cue="stand_position", t="81", confirm="79", onset="76", audit_t="81",
             phase="stand", qualified="1", task_relevance="unknown")
    enriched = enrich(e, obs)
    assert enriched["task_relevance"] == "unknown"
    assert enriched["cue_reliable"] == 1 and enriched["alignment_reliable"] == 0
    assert enriched["alignment_now"] == "?" and enriched["alignment_now_raw"] == "1"
    assert enrich(dict(e, t="", qualified="0"), obs)["position_now"] == "?"


def test_zip_union_preserves_gaps():
    assert union([dict(start=s, stop=s+32) for s in (55, 20, 0, 87)]) == [[0, 52], [55, 119]]
