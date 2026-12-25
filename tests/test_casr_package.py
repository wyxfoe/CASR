"""The development packet must not silently merge repeats or count absent measurements as failures."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from package_casr_development import comparison, paired, publish, stages


def test_comparison_counts_the_matched_discordant_pairs():
    q = {("warm", 9000): True, ("warm", 9001): False, ("night", 9000): True}
    p = {("warm", 9000): False, ("warm", 9001): False, ("night", 9000): True}
    r = comparison("lighting", "recog/07", "parallel", q, p)
    assert (r["n"], r["scenes"], r["query_only"], r["reference_only"]) == (3, 2, 1, 0)
    assert r["query_minus_reference_pp"] == pytest.approx(33.3333)
    with pytest.raises(ValueError, match="unpaired"):
        comparison("lighting", "recog/07", "parallel", q, {("night", 9000): True})
    with pytest.raises(ValueError, match="missing"):
        comparison("lighting", "recog/07", "parallel", q, {**p, ("warm", 9000): None})
    e = dict(task="recog/07", policy="parallel", train_seed=0, scene_seed=9002, success=False)
    with pytest.raises(ValueError, match="duplicate"):
        paired([e, e], [])


def test_stage_binary_fields_and_missing_durations():
    a = dict(task="recog/07", policy="query", success=False, effective_gel_contact="True",
             target_gel_contact=False, grasp="False", correct_choice=False, wrong_choice=False,
             stable_correct_placement=False, contact_events=1, distinct_caps_touched=1, contact_to_selection_s=None)
    b = dict(a, grasp=True, wrong_choice=True, contact_to_selection_s=.6)
    r, = stages([a, b])
    assert (r["n"], r["grasp"], r["effective_gel_contact"]) == (2, 1, 2)
    assert (r["contact_to_selection_s_n"], r["contact_to_selection_s_median"]) == (1, .6)
    with pytest.raises(ValueError):
        stages([dict(a, grasp=None)])


def test_verify_only_and_no_partial_replacement(tmp_path):
    one = tmp_path/"one"
    two = tmp_path/"two"
    two.write_bytes(b"ok")
    with pytest.raises(ValueError):
        publish({one: b"x", two: b"change"}, False)
    assert not one.exists() and two.read_bytes() == b"ok"
    with pytest.raises(ValueError):
        publish({one: b"x"}, True)
    assert not one.exists()
    publish({one: b"x", two: b"ok"}, False)
    publish({one: b"x", two: b"ok"}, True)
