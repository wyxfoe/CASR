"""Protocol invariants for M02, M03, M04 and paired episode summaries."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from tacmind_tactile import center,objective
from report_tacmind import episode_sum,Paired
from takeover_casr import ARMS,ordered,swap_inputs


def test_window_centering_loses_static_contact_but_reference_keeps_it():
    x = torch.ones(2,32,2,28,16)
    ref = x[0,0]*.25
    a,b = [center(x,mode,ref,.5) for mode in ("template","window")]
    assert a.shape==b.shape==(4,32,1,28,16)
    assert torch.all(a==1.5) and torch.all(b==0)
    assert objective(a,b,1)==objective(a,b,0)
    b[:,16:]=1
    assert objective(a,b,1)>objective(a,b,0)


def test_bootstrap_retains_window_weights_and_draw_errors():
    y = np.zeros((4,16,8))
    p = np.stack([y.copy() for _ in range(4)])
    p[0,0,:,:7] = .002
    p[1,0,:,:7] = -.002
    err = episode_sum(p,y,[0,1])
    np.testing.assert_allclose(err,[[2,0],[0,0]])
    pair = Paired([1,3])
    arm = np.stack([err[0]]*3)
    assert np.isclose(pair.summary(arm)["rmse"],np.sqrt(.5))
    assert pair.difference(arm,arm)["interval"]==[0,0]


def test_trial_order_balanced_in_each_position():
    schedule = [ordered(i,l,m) for i in range(12) for l in (0,1) for m in (0,1)]
    assert all(set(s)==set(ARMS) for s in schedule)
    for column in zip(*schedule):
        assert all(column.count(k)==8 for k in ARMS)


def test_swap_uses_only_pre_handoff_sensors(tmp_path):
    d = tmp_path/"g100"
    d.mkdir()
    rgb = np.array([3])
    np.savez(d/"l0_m1.npz",touch=np.arange(80))
    np.savez(d/"l1_m0.npz",video=np.array([9]))
    left,pad = swap_inputs(tmp_path,"g100",0,0,"query_other_touch",rgb)
    assert left is rgb
    np.testing.assert_array_equal(pad,np.arange(32))
    right,no_pad = swap_inputs(tmp_path,"g100",0,0,"query_other_layout",rgb)
    assert right[0]==9 and no_pad is None
