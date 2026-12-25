"""Regression tests for the independent clock conversion and causal grid."""
import pytest

from timeline_window_clock import (first_run, fr3_grid, indices, phase, positions, request_frame,
                                   ticks, timing_metrics)
from timeline_window_protocol import verify


def spec(n, stride):
    return dict(T=n, d=stride, offsets=list(range(-(n-1)*stride,1,stride)))


def test_9002_exact_10ms_and_inclusive_request():
    onset = ticks("2.34")
    t = request_frame(onset)
    assert (onset,t,request_frame(onset+4)) == (234,48,48)
    assert request_frame(240) == 48 and request_frame(241) == 52
    assert indices(t,spec(4,2)) == (42,44,46,48)
    assert indices(t,spec(4,8)) == (24,32,40,48)
    with pytest.raises(ValueError):
        ticks("2.349")


def test_pre_and_post_boundary_use_independent_exact_times():
    r = timing_metrics(48,spec(4,8),160,234)
    assert r["exact"] and r["near"] and not r["post2"]
    assert r["anchor_group"] == "E" and r["post_group"] == "L"
    assert positions([100,150,200,240],150,240) == "EL"
    q = timing_metrics(48,spec(4,2),160,230)
    assert q["post2"] and q["n_near"] == 2 and not q["spans"]
    assert phase(spec(4,8),4) == [0]
    assert phase(spec(16,2),4) == [0,2]
    assert phase(spec(4,10),8) == [1,3,5,7]


def test_five_consecutive_samples_do_not_bridge_gap():
    assert first_run([1,1,1,1,0,1,1,1,1,1],5) == 5
    assert first_run([1,1,0,1,1],5) is None


def test_padded_request_counts_unique_times():
    r = timing_metrics(0,spec(32,1),0,0)
    assert (r["pad"],r["unique"],r["n_post"],r["post2"]) == (True,1,1,False)
    assert not r["near"]


def test_segment_boundaries_and_zero_padding():
    assert fr3_grid(0,47)==[] and fr3_grid(0,48)==[31]
    assert fr3_grid(1,56)==[39]
    assert indices(39,spec(32,1),1,56)[0] == 8
    with pytest.raises(ValueError, match="cross-segment"):
        indices(31,spec(32,1),1,56)
    with pytest.raises(ValueError, match="cross-segment"):
        indices(31,spec(32,1),1,56,True)
    with pytest.raises(ValueError, match="request"):
        indices(56,spec(4,10),1,56,True)
    with pytest.raises(ValueError, match="future"):
        indices(48,{"T":4,"d":2,"offsets":[-4,-2,0,2]})
    assert indices(4,spec(4,2),repeat=True) == (0,0,2,4)


def test_untrusted_manifest(tmp_path):
    x=tmp_path/"count"
    x.write_text("5")
    with pytest.raises(ValueError,match="checksum"):
        verify(x,"0"*64)
