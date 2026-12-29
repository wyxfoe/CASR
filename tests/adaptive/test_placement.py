"""Cross-check the physical lift split without ever redefining task success."""
from itertools import product

import pytest

from adaptive_publication import split_lifts, lift_contrasts


def sample(lift, success):
    return dict(correct_lift=str(int(lift)), success=str(bool(success)))


def test_all_four_lift_states_and_all_official_outcomes():
    pairs = [(sample(a,b),sample(c,d)) for a,b,c,d in product((0,1),repeat=4)]
    counts = dict(pairs=16, wins=4, ties=8, losses=4)
    assert split_lifts(pairs, counts) == [16,4,4,4,4,1,1,1,1,2,2]
    with pytest.raises(ValueError, match="official pairs"):
        split_lifts(pairs[:-1], counts)
    pairs[0][0]["success"] = ""
    with pytest.raises(ValueError, match="unobserved"):
        split_lifts(pairs, counts)


def test_missing_side_excluded_without_picking_different_training_seed():
    class Results:
        e = {("T2","Full","1","9100"):sample(1,1),
             ("T2","DPX","1","9100"):sample(1,0),
             ("T2","Full","2","9100"):sample(0,0),
             ("T2","DPX","0","9100"):sample(0,0)}

        def contrasts(self, group):
            return ["Full-DPX","(Full-IS)-(SD-SS)"]

        def pair(self, group, c):
            assert c == "Full-DPX"
            return dict(pairs="1",wins="1",ties="0",losses="0")

    assert list(lift_contrasts(Results(), "T2")) == [["Full-DPX",1,0,0,1,0,0,0,1,0,0,0]]
