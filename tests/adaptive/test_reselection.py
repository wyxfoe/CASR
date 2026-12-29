"""Use synthetic contact records only. Key steps are zero-based control ticks."""
import pytest

from adaptive_reselection import CAPS, event_record, first, digest_cases

wrong, target, other = CAPS


def case(lift="15", later="", confirm="13"):
    row = dict(score_sha256="abc", probes="2", queue="T2", scene="9100",
               mode="NF", seed="2", selection=wrong, selection_t="4",
               success="0", first_rejection_confirm_i=confirm, target_lift_i=lift)
    contacts = [dict(event="1", start_i="2", rejection="0", cap=wrong, ambiguous="0",
                     attempt_t="4", lift_i="5"),
                dict(event="2", start_i="10", rejection="1", cap=other, ambiguous="0",
                     attempt_t=later, withdrawal_confirm_i=confirm, lift_i="14")]
    return row, contacts, {wrong:"5", target:lift, other:"", "score_sha256":"abc"}


def test_lift_first_state_and_previously_issued_request():
    e = event_record(*case())
    assert e["global_selection"] == wrong and not e["global_issued_after"]
    assert e["later_choice"] == target and e["correct"] and e["different_object"]
    assert (e["later_command"], e["later_request"]) == (14,12)
    assert e["request_is_earlier"]


def test_excludes_probe_local_lift_and_keeps_repeat_pulls():
    e = event_record(*case(lift=""))
    assert e["later_choice"] == "none" and e["correct"] is None
    e = event_record(*case(lift="", later="16", confirm="16"))
    assert e["later_choice"] == other and not e["different_object"] and not e["correct"]
    assert e["later_request"] == 16 and not e["request_is_earlier"]


def test_ambiguity_and_first_choice_guard():
    assert first([(16, target), (16, wrong)], [], 15) == ("unknown", None)
    assert first([(16, target)], [17], 15) == ("unknown", None)
    assert first([], [17], 15) == ("unknown", None)
    row, obs, obj = case()
    row["selection_t"] = "5"
    with pytest.raises(ValueError, match="whole-trial"):
        event_record(row, obs, obj)
    row["selection_t"] = "4"
    obj[target] = "99"
    with pytest.raises(ValueError, match="target clock"):
        event_record(row, obs, obj)


def test_disagreement_directions_and_denominators():
    a = dict(success="0", after=event_record(*case()))
    b = dict(success="True", after=None)
    c = dict(success="False", after=event_record(*case(lift="")))
    data = list(digest_cases([(a,b),(b,c),(b,b)], "NF", "V"))
    assert [r["pairs"] for r in data] == [3,3,1,1,1,1]
    assert [r["eligible"] for r in data] == [1,1,0,1,1,0]
    assert [r["later"] for r in data] == [1,0,0,0,1,0]
