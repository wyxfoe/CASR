"""Time alignment and split checks for nominal native external baselines."""
from collections import Counter,deque
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from eval_openvitac_native import schedule,sensor_packet
from report_tacmind_generalization import aggregate
from train_native_rgb import executed
from univtac_data import aligned,sensors
from eval_univtac import policy_input, policy_block
from report_univtac import assess, local_pose, predicate
from report_univtac_tracking import measures


def test_measured_before_and_after_an_action_are_separate():
    q=np.zeros((11,9),dtype=np.float32)
    q[1:,0]=.001
    q[9:,0]=.010
    q[8:,7]=.00002
    cmd=q[1:,:8].copy()
    rows=measures(q,cmd,dict(condition_means=np.zeros(32),condition_scales=np.ones(32),
                  absolute_training_peak_z=1,max_train_step_rad=.002),True)
    assert [r["step"] for r in rows]==[1,9]
    assert rows[0]["block_arm_tracking_mae_mrad"]==0
    assert rows[1]["first_target_vs_measured_max_rad"]==pytest.approx(.009)
    assert rows[1]["block_arm_tracking_mae_mrad"]==0
    assert rows[1]["finger_change_1_um"]==pytest.approx(20.)
    assert rows[1]["steps"]==2 and rows[1]["exceeds_largest_demonstration_increment"]
    assert "max_abs_finger_lag_z" not in measures(q,cmd,dict(max_train_step_rad=.002),False)[0]


def test_clean51_pose_uses_local_goal_offset_and_strict_bounds():
    pad=np.array([.4,.08,.002,1.,0,0,0])
    other=pad.copy()
    other[1]=-.08
    prism=np.array([[.35,0,.04,1.,0,0,0],[.4,.08,.017,1.,0,0,0]])
    good,record,_=assess(prism,pad,other)
    assert good.tolist()==[False,True] and record["stage"]=="success"
    assert assess(prism,other,pad)[1]["stage"]=="other_pad_pose_reached"
    tilted=np.array([.4,.08,.002,2**-.5,0,2**-.5,0])
    item=tilted.copy()
    item[0]+=.015
    pos,cos=local_pose(item[None],tilted)
    np.testing.assert_allclose(pos,0,atol=1e-12)
    assert predicate(pos,cos)[0]
    assert predicate(np.array([[0,0,.01],[0,.02,0],[0,0,0]]),np.array([1,1,.965])).sum()==0


def test_clean51_two_streams_and_finger_units():
    seq=deque((np.full(8,i),np.full((2,1,1,3),i),np.full((2,28,16),i)) for i in range(32))
    i,x=policy_input(seq,"diffusion")
    assert i==1 and set(x)=={"state","rgb"}
    np.testing.assert_array_equal(x["rgb"][:,0,0,0,0],[30,31])
    assert policy_input(seq,"query")[1]["touch"][-1,0,0,0]==31
    v=np.arange(128,dtype=np.float32).reshape(16,8)/128
    y=v.copy()
    y[:,7]*=.04
    for arm,start in (("act",0),("diffusion",1)):
        p,e=policy_block(dict(block=v,target=y[start:start+8]),arm)
        np.testing.assert_array_equal(p,y)
        np.testing.assert_array_equal(e,y[start:start+8])
    with pytest.raises(AssertionError):
        policy_block(dict(block=v,target=y[:8]),"diffusion")
    np.testing.assert_array_equal(policy_block(dict(target=y),"query")[1],y[:8])


def test_two_adjacent_camera_observations_only():
    rows=deque((np.full(8,i),np.full((2,1,1,3),i),np.full((2,28,16),99)) for i in range(32))
    packet=sensor_packet(rows,"diffusion")
    assert set(packet)=={"rgb","state"}
    np.testing.assert_array_equal(packet["state"][:,0],[30,31])
    np.testing.assert_array_equal(packet["rgb"][:,0,0,0,0],[30,31])
    assert sensor_packet(rows,"vision")["rgb"][:,0,0,0,0].tolist()==[25,27,29,31]
    acts=np.arange(16*8).reshape(16,8)
    np.testing.assert_array_equal(executed(acts,"act"),acts[:8])
    np.testing.assert_array_equal(executed(acts,"diffusion"),acts[1:9])


def test_native_orders_and_labels():
    cases=schedule("weight_classification",False,"rgbnative01")
    assert len(set(cases))==len(cases)==8
    assert Counter(x[1] for x in cases[::2])=={"act":2,"diffusion":2}
    q=np.arange(30*8,dtype="f").reshape(-1,8)
    x,y=aligned(q)
    np.testing.assert_array_equal(x,q[:-1])
    np.testing.assert_array_equal(y,q[1:])
    view=np.zeros((270,480,3),dtype="u1")
    pad=np.zeros((240,320,3),dtype="u1")
    state,views,tactile=sensors(np.arange(9),[view,view],[pad,pad])
    assert state.tolist()==list(range(8)) and views.shape==(2,256,256,3) and tactile.shape==(2,28,16)
    with pytest.raises(ValueError):
        sensors(np.arange(8),[view,view],[pad,pad])


def test_official_presets_keep_repeated_geometry_denominator():
    rows=[dict(look=look,mode="query",scene=s,success=(s<=9001),family="lighting",
               nominal_success=(s<=9002)) for look in ("warm","cool") for s in range(9000,9005)]
    last, = (r for r in aggregate(rows) if r["unit"]=="all")
    assert last["scenes"]==5 and last["n"]==10 and last["lost"]==2 and last["successes"]==4
    with pytest.raises(ValueError):
        aggregate(rows+rows[:1])
    with pytest.raises(ValueError):
        aggregate(rows[:-1])
