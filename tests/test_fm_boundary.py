"""Boundary, scale and observation contract for the isolated FM diagnosis."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from fm_boundary_audit import align, diffs, overlap, physical_condition
from fm_boundary_worker import accept
from fm_vision_probe import controlled, integrate
from eval_fm_boundary import Observer
from eval_univtac import policy_block
from openvitac_fm import loss, statistics
from train_tacmind import noise
from univtac_data import aligned, TASK
from train_openvitac_native import native_windows


def test_joint_signed_identity_and_alignment():
    old=np.array([1.,-3.])
    vec=diffs(np.array([.8,-2]),old,-old,np.array([-.5,4]),np.array([.5,1]),np.array([-1,2]))
    np.testing.assert_array_equal(vec["new_minus_old"],[-2,6])
    np.testing.assert_array_equal(vec["sent_minus_pre"],[-1,3])
    np.testing.assert_array_equal(vec["post_minus_sent"],[-.5,-2])
    for mode,prefix,start,width in (("vision",8,0,8),("act",8,0,8),("diffusion",8,1,7),("query",4,0,12)):
        p=np.stack([np.arange(16)[:,None]+j*prefix for j in range(3)])
        blocks,i=align(p,mode)
        assert i==start
        a,b=overlap(blocks,1,prefix)
        np.testing.assert_array_equal(a,b)
        assert len(b)==width and a[0]==prefix+start
    with pytest.raises(ValueError):
        overlap(np.zeros((3,4,8)),1,4)


def test_next_state_and_first_finger():
    q=np.arange(27*8,dtype="f").reshape(27,8)*.0001
    c,y=native_windows(*aligned(q))
    np.testing.assert_array_equal(c,physical_condition(q[:len(c)],False))
    np.testing.assert_array_equal(c[0,8:],np.zeros(24))
    np.testing.assert_array_equal(c[4,24:],c[4,:8]-c[0,:8])
    np.testing.assert_array_equal(c[8,24:],c[8,:8]-c[0,:8])
    np.testing.assert_allclose(y[0,:,7]*.04,q[1:17,7],atol=1e-8)
    np.testing.assert_array_equal(y[0,8],y[8,0])
    np.testing.assert_array_equal(y[0,8,:7],q[9,:7])
    z=np.column_stack((q,q[:,7]*2))
    assert physical_condition(z,True).shape==(len(z),36)
    np.testing.assert_array_equal(physical_condition(z,True)[8,27:],z[8]-z[0])


def test_only_extreme_finger_differences_are_transformed():
    n={"cm":torch.ones(32)*.1,"cs":torch.ones(32)*.5}
    c=n["cm"][None].clone()
    c[0,[7,14,15,23,31]]=torch.tensor([5.,8.,-4.,1.,5.])
    x0=controlled(c,n,"native")
    z=controlled(c,n,"physical_zero")
    assert torch.nonzero(x0!=z)[:,1].tolist()==[15,31]
    torch.testing.assert_close(z[0,[15,31]],torch.tensor([-.2,-.2]))
    torch.testing.assert_close(controlled(c,n,"finger_cap")[0,[15,31]],torch.tensor([-3.5,3.5]))
    torch.testing.assert_close(x0,(c-n["cm"])/n["cs"])
    assert statistics(np.zeros((2,32)),np.zeros((2,8)))["cs"][7]==np.float32(1e-5)


def test_native_seed_midpoint_replay_and_decode():
    eps=noise(0,TASK,8800,8)[None]
    torch.testing.assert_close(eps,noise(0,TASK,8800,8)[None],rtol=0,atol=0)
    assert not torch.equal(eps,noise(0,TASK,8800,0)[None])
    x=torch.zeros(1,32)
    target=torch.zeros_like(eps)+.25
    def flow(a,t,global_cond):
        assert global_cond is x
        return target-eps
    n={"ys":torch.ones(8)*2,"ym":torch.ones(8)}
    assert loss(flow,x,target,eps,torch.tensor([.5]))==0.
    y=integrate(flow,x,eps,n,track=True)
    assert y["call_times"].shape==(20,)
    np.testing.assert_allclose(y["output_z"],.25,atol=2e-6)
    np.testing.assert_array_equal(y["call_inputs"][0],eps[0].numpy())
    np.testing.assert_allclose(y["physical"][:,7],.06,atol=1e-6)
    np.testing.assert_allclose(y["physical"][:,:7],1.5,atol=5e-6)
    a,u=policy_block(dict(target=y["physical"]),"vision")
    np.testing.assert_array_equal(a[:8],u)


def test_observer_does_not_request_a_second_frame_or_send_privileged_state():
    log=[]
    v=torch.arange(9)[None].float()
    cmd=NS(get_dof_position_targets=lambda:v,get_dof_velocity_targets=lambda:v*2)
    data=NS(joint_pos_target=v,joint_stiffness=v,joint_damping=v,joint_vel=v)
    robot=NS(data=data,_joint_pos_target_sim=v,root_physx_view=cmd)
    base={"tactile":{f"{side}_tactile":{"press_depth":torch.tensor([.1,.23])} for side in ("left","right")}}
    def get():
        log.append(1)
        return base
    t=NS(_robot_manager=NS(robot=robot,_all_ids=torch.arange(8,-1,-1)),_physics_step_count=10,_get_observations=get)
    wrapper=Observer(t)
    wrapper.mode="eval"
    assert wrapper._get_observations() is base and log==[1] and t.mode=="eval"
    np.testing.assert_array_equal(wrapper.rows[0]["adopted"],np.arange(8,-1,-1))
    packet=dict(key=np.array([0,8800,0]),rgb=1,state=1,touch=1)
    assert accept(packet,None,{})==(8800,0,dict(rgb=1,state=1,touch=1))
    for bad in (dict(key=[1,8800,0]),dict(key=[0,8806,0]),dict(key=[0,8800,8]),dict(item=1)):
        with pytest.raises(ValueError):
            accept({**packet,**bad},None,{})


def test_strict_continuity_independent_from_score_and_recurrence():
    from verify_fm_campaign import qualify
    good=dict(second_rewrite_mrad=20,second_cmd_jump_mrad=25,second_block_mae_mrad=1,
              later_rewrite_gt50=0,boundary_jump_max_mrad=50,within_jump_max_mrad=50,
              peak_post_step_mae_mrad=5,all_mae_mrad=1.1,success=0)
    assert qualify(good)["strict_all"]==1
    late={**good,"success":1,"later_rewrite_gt50":1}
    assert qualify(late)["strict_second"]==1 and qualify(late)["strict_all"]==0
    assert not qualify({**good,"second_cmd_jump_mrad":25.1})["strict_second"]


def test_finger_sources_residual_and_reset_identity():
    from summarize_fm_boundary import finger_parts
    rows=[dict(group="archive",policy="vision",scene=8800,t=i,
               finger_pre_um=6700+2*i,finger_target_um=6705+i,z15=0,z23=0,z31=0) for i in range(9)]
    results=list(finger_parts(rows))
    d1,d4,d8=results[-3:]
    assert d8["actual_motion_um"]==16
    assert d8["initial_request_minus_reset_um"]==5
    assert d8["subsequent_command_delta_um"]==7
    assert d8["residual_change_um"]==4
    assert d1["residual_change_um"]==1 and d4["residual_change_um"]==4
    assert d4["initial_request_minus_reset_um"]==0


def test_embedding_signed_decomposition_no_norm_addition():
    from fm_condition_projection import decompose
    w=np.eye(32)
    z=np.zeros(32)
    x=z.copy()
    x[[1,15]]=[3,4]
    value=decompose(w,z,x,z)
    assert value["finger_lag_delta_norm"]==4 and value["remaining_delta_norm"]==3
    assert value["delta_norm"]==5
