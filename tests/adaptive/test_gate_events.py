"""Eligible-event denominators respect observation and control clocks."""
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("adaptive_event_gates")


def test_next_clock_requires_two_active_requests(api):
    req={4:.1,8:.6,12:.5}
    first=api.event_pair(4,4,req)
    assert first["reason"]=="no_active_prior_request"
    assert api.event_pair(6,4,req)["delta"]==pytest.approx(.5)
    assert api.event_pair(8,4,req)["follow_t"]==8
    assert api.event_pair(13,4,req)["reason"]=="no_active_following_request"
    assert api.event_pair("",4,req)["reason"]=="event_absent_or_unknown"
    assert api.event_pair(9,8,{8:.25,16:.3})["delta"]==pytest.approx(.05)


def test_empty_post_arrival_is_not_a_zero_change(api):
    key=dict(queue="U1", mode="Full", seed=1,scene=8801)
    raw=[dict(**key,steps=15,first_pad_state=14)]
    gate=dict(**key,gate="gf")
    gates=[dict(**gate,axis="request_t",value=t,mean=v,n=320) for t,v in [(0,.3),(8,.5)]]
    gates.append(dict(**gate,axis="all_active",n=640,p05=.3,p50=.4,p95=.5,
                      request_t_share=1.,tau_share=0.,action_share=0.,interaction_share=0.,
                      le_005=0,ge_095=0))
    report=api.summarize(raw,gates)
    summary=report["event_gate_summary"][0]
    assert summary["no_follow"]==1 and summary["paired"]==0 and summary["mean_delta"] is None
    assert report["online_gate_axes"][0]["values"]==640
    with pytest.raises(ValueError,match="duplicate or partial request"):
        api.summarize(raw,gates+[gates[0]])
