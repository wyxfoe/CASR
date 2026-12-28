from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return import_module("adaptive_gradient_evidence")


def test_no_angle_for_separate_parameters(geometry):
    summaries=geometry.summarize([dict(direct=1,second=2,size_ratio=.5)])
    assert summaries["cos_n"]==summaries["full_cos_second_n"]==0
    assert summaries["cos_median"] is None and summaries["size_ratio_median"]==.5


def test_local_and_total_projection_may_differ(geometry):
    common=dict(direct=2.,second=1.,cos=-1.,dot=-2.,full=2.,gate=3.,
                sum_cos_second=-1.,full_cos_second=1.,fixed=1.,add_error_l2=0.,
                add_error_rel=0.)
    a=geometry.observation({},common)
    b=geometry.observation({},dict(common, gate=0.,full=1.,full_cos_second=-1.))
    s=geometry.summarize([a,b])
    assert s["sum_cos_second_negative"]==2 and s["full_cos_second_negative"]==1
    assert s["negative_in_both"]==1 and s["size_ratio_median"]==2
    with pytest.raises(ValueError,match="dot"):
        geometry.observation({},dict(common,dot=2.))
    with pytest.raises(ValueError,match="zero angle"):
        geometry.observation({},dict(common,direct=0.))
