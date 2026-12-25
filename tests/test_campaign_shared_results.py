from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from campaign_shared_ledger import check_disjoint
from campaign_shared_results import movement, path_metrics


def peer(job, role, gpu, start, end):
    return dict(job_id=job,role=role,gpu=gpu,pid=1,exit_code=0,
                start=f"2026-01-01T00:00:0{start}Z", end=f"2026-01-01T00:00:0{end}Z")


def test_lock_identity_and_single_simulation():
    a = peer("a_parallel","sim","gpu0",1,4)
    b = peer("a_query","sim","gpu0",4,7)
    check_disjoint([a,b,peer("a_parallel","model","gpu1",1,4)])
    for p in (dict(a),peer("a_query","sim","gpu2",3,7),peer("b_s2","model","gpu0",2,3),
              dict(b,exit_code=1)):
        with pytest.raises(ValueError):
            check_disjoint([a,p])


def sample():
    return dict(target=np.zeros((32,8)), q=np.zeros((33,9)),predicted=np.zeros((4,16,8)))


def test_overlapping_plans_and_recurrence():
    z=sample()
    z["predicted"][0,8,3]=.020
    z["target"][7,0]=.025
    z["q"][8,0]=.025
    z["predicted"][1,8,6]=-.064
    z["predicted"][:,:,7]=20  # must not be counted as arm
    score=movement(z)
    assert score["strict_second"] and not score["strict_all"]
    assert score["second_rewrite_mrad"]==20 and score["second_cmd_jump_mrad"]==25
    assert score["first_alarm"]==score["peak_rewrite_t"]==16
    assert score["first_recovery"]==17 and score["peak_rewrite_axis"]==7
    assert score["all_mae_mrad"]==0


def test_post_step_error_is_computed_after_command():
    z=sample()
    z["q"][9,0]=.042
    r=movement(z)
    assert r["first_mae_mrad"]==0
    assert r["second_block_mae_mrad"]==pytest.approx(.75)
    assert r["first_post_gt5"]==8 and r["first_recovery"]==9
    assert r["strict_second"] and not r["strict_all"]


def test_signed_axis_is_independent_of_score():
    a=np.tile([0.,0.,0.,1.,0.,0.,0.],(33,1))
    z=dict(green=a.copy(),orange=a.copy(),item=a.copy())
    z["green"][:,1]=.08
    z["orange"][:,1]=-.08
    z["item"][1:,1]=.08  # at the wrong pad but too low
    info=path_metrics(z,"orange")
    assert info["axis_8_mm"]==pytest.approx(-80) and info["first_other"] is None
    z["item"][9:,2]=.015
    assert path_metrics(z,"orange")["first_other"]==9
    assert path_metrics(z,"green")["min_goal_mm"]==0
    assert path_metrics(z,"green")["axis_48_mm"] is None
