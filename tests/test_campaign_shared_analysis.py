from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from campaign_shared_census import table
from campaign_shared_media import observations
from campaign_shared_ledger import check_agreement


def test_preset_and_seed_are_both_required():
    entries=[dict(look=look,scene=9001,policy=mode,task="recog/07",success=int(outcome))
             for look in ("night","warm") for mode,outcome in
             (("query",look=="night"),("parallel",False),("vision",look=="warm"))]
    a=table(entries,"preset","total")
    assert (a["total"],a["n_per_policy"],a["success"])==(6,2,2)
    assert a["query_only_vs_vision"]==a["vision_only_vs_query"]==1
    assert a["same_as_vision"]==0 and a["same_as_parallel"]==1
    assert a["parallel"]==0 and a["act"]==""
    with pytest.raises(ValueError):
        table(entries[:-1],"preset","total")
    with pytest.raises(ValueError):
        table(entries+[entries[-1]],"preset","total")


def test_no_extra_command_at_the_last_state():
    a=np.array([0.,1.])
    trial=dict(run="test",n=1,project=a,d=a,local=np.zeros((2,3)),correct=a,other=a,cos=a,
               alarm=a,rw=[np.nan,np.nan],jump=[np.nan,np.nan],error=[1.1,np.nan])
    start,end=observations([trial])
    assert start["error_cmd_mrad"]==1.1 and start["rw_cmd_mrad"]==""
    assert end["state"]==1 and end["official_at_state"]==1 and end["seconds"]==1/60
    assert end["error_cmd_mrad"]==end["alarm_command_t"]==""


def test_task_score_cannot_override_later_instability():
    common=dict(scene="8803",success="1",steps="297",requests="38",strict_second="1",
                strict_all="0",any_alarm="1",all_mae_mrad="2.845",second_block_mae_mrad="0.5")
    old=dict(common,checkpoint="1",edited_requests="37",lag1="36",lag4="36",lag8="36",
             first_alarm="40",first_recovery="",peak_rewrite="111",peak_jump="107")
    new=dict(common,checkpoint_sha256="1",n_edited_requests="37",n_edited_lag1="36",
             n_edited_lag4="36",n_edited_lag8="36",first_alarm_t="40",recovery_after_alarm_t="",
             max_rewrite_mrad="111",peak_jump_mrad="107")
    check_agreement(old,new)
    with pytest.raises(ValueError):
        check_agreement(old,dict(new,strict_all="1"))
    with pytest.raises(ValueError):
        check_agreement(old,dict(new,success="0"))
