from types import SimpleNamespace
import torch
import numpy as np
import pytest

from scripts.casr_st.controller.timing import current_packets, instruments, REVISIONS


def test_timing_scope_and_public_current_packet():
    assert set(REVISIONS) == {"NF_CUR","NF","NF_SHORT","V_SHORT"}
    rgb=np.arange(17)
    data=dict(rgb=rgb, touch=np.arange(32))
    _,_,out=current_packets([(1201007,52,data)])[0]
    np.testing.assert_array_equal(out["rgb"],np.full(17,16))
    assert np.array_equal(rgb,np.arange(17))
    assert out["touch"] is data["touch"]


@pytest.mark.parametrize("mode",["NF_CUR","V_SHORT","NF_SHORT"])
def test_component_calls_do_not_include_inactive_paths(mode):
    frame=torch.arange(17).reshape(1,17,1,1,1,1)
    worker=SimpleNamespace(vm=0,net=0,rest=0,scale=0)
    api=SimpleNamespace(visual_tokens=lambda _,x:x.half(),
                        tactile_tokens=lambda a,b,c,x:(x.half(),None))
    features={"current":frame[:,-1:].half().expand(-1,4,-1,-1,-1,-1),"length":torch.tensor(31)}
    if mode != "NF_CUR":
        features["past"]=frame[:,:-1].half()
    if mode != "V_SHORT":
        features["touch"]=torch.arange(32).half()
    inputs=frame,torch.arange(32),features["length"]
    assert set(instruments(worker,api,mode,inputs,features)) == set(features)-{"length"}
    with pytest.raises(ValueError):
        instruments(worker,api,mode,inputs,dict(features,instant=0))
