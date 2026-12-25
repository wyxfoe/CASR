"""Independent endpoints must not reward class preference or count a recovery twice."""
import pytest
from s3_campaign_contract import LABELS, PAD
from s3_campaign_ledger import classify, group


def episode(scene, first, success):
    cat = LABELS[scene]
    return dict(mode="query", choice=cat, scene=scene, first_pad=first,
                first_correct=int(first==PAD[cat]), success=success, strict_second=1,
                strict_all=0, joint=0, first16_mae=0., all_mae=0., rewrite8=0.,
                jump8=0., block2_mae=0., max_jump=0., max_rewrite=0.)


@pytest.mark.parametrize("side",["orange","green"])
def test_balance_single_side(side):
    rows = [episode(s,side,int(side==PAD[c])) for s,c in LABELS.items()]
    r=group(rows)
    assert r["balanced_first_correct"] == r["balanced_success"] == .5
    assert r["success"] == (3 if side=="orange" else 2)


def test_initial_error_successful_recovery_and_no_hit():
    a=[episode(s,"green",1) for s in LABELS]
    a[3]=episode(8803,"none",0)
    r=group(a)
    assert r["balanced_first_correct"] == .5
    assert r["balanced_success"] == pytest.approx(5/6)
    assert r["rough_none"] == 1 and r["rough_success"] == 2 and r["joint"]==0
    for bad in (a[1:], a+[a[0]], a[1:]+[a[1]]):
        with pytest.raises(ValueError):
            group(bad)


def test_proxy_band_inclusive():
    assert [classify(v) for v in (-1.001,-1,0,1,1.001)] == [
        "orange","undetermined","undetermined","undetermined","green"]
