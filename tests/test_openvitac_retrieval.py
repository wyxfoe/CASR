"""Tests for matched retrieval comparisons and branch-specific counterfactuals."""
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tacloop.casr import CASR
from openvitac_fm import condition
from openvitac_retrieval import metrics, screen_effect
from eval_openvitac_retrieval import (keep_mask, matched_donors, path_readout, run_case,
                                      selection, specifications)


def test_pairing_does_not_count_draws_or_seeds_as_episodes():
    result=screen_effect([[1.,1.,-1.],[3.,3.,1.]],[7,7,8])
    assert result['mean']==pytest.approx(4/3)
    assert result['positive_episodes']==1
    assert result['episodes']=={'7':2.,'8':0.}
    assert result['episode_ci95']==[0.,2.]
    y=np.zeros((1,16,8))
    assert metrics(np.stack([y+.001,y-.001]),y)['joint16'][0]==pytest.approx(1.)


def test_match_preserves_time_and_does_not_see_future():
    names=['episode_000010','episode_000020','episode_000030']
    data={n:np.full((12,8),v,dtype='f') for n,v in zip(names,[2,5,8])}
    ids=np.array([[42,0],[42,7]])
    c=condition(np.full((2,9,8),4,dtype='f'))
    def match():
        return matched_donors(data,names,c,ids,np.array([0,0]),np.array([0,1,0]),np.ones(32))
    donors,_=match()
    assert donors['same'].tolist()==[[10,0],[10,7]]
    assert donors['other'].tolist()==[[20,0],[20,7]]
    for array in data.values():
        array[8:]=100
    np.testing.assert_array_equal(donors['same'],match()[0]['same'])
    ids[0,0]=10
    with pytest.raises(ValueError,match='separation'):
        match()


def test_plate_masks_are_spatially_matched_within_camera_and_time():
    labels=torch.tensor([0,1])
    a,b=keep_mask(labels),keep_mask(labels,False)
    assert torch.equal(a,b.flip(0))
    assert (~a[0]).nonzero().flatten().tolist()==[13,29]
    assert (~a[1]).nonzero().flatten().tolist()==[14,30]
    assert a[:,32:].all()
    weights=torch.zeros(2,2,3,64)
    weights[0,:,:,13]=1.
    weights[1,:,:,14]=1.
    change=selection(weights,weights.flip(0),labels)
    assert torch.equal(change['video_tv'],torch.ones(2))
    assert torch.equal(change['target_minus_other_change'],2*torch.ones(2))


@pytest.mark.parametrize('mode',['parallel','hybrid'])
def test_only_query_is_replaced_and_hooks_removed(mode):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(31)
        module=CASR(dim=16,heads=2,fusion=mode,zero_init_out=False).eval()
        h,z,m=torch.randn(2,3,16),torch.randn(2,4,16),torch.randn(2,64,16)
        donor=z.flip(0)
        native,info=module(h,z,m,return_attn=True)
        assert torch.equal(native,path_readout(module,h,z,m,z_query=z))
        mixed,extra=path_readout(module,h,z,m,z_query=donor,attn=True)
        swapped,sw=module(h,donor,m,return_attn=True)
        assert torch.equal(extra['video'],sw['video'])
        assert torch.equal(mixed,native)==(mode=='parallel')
        assert not torch.equal(mixed,swapped)
        direct,d=path_readout(module,h,donor,m,z_query=z,attn=True)
        assert torch.equal(d['video'],info['video'])
        assert not torch.equal(direct,native)
        assert not module.norm_q._forward_pre_hooks
        assert torch.equal(native,module(h,z,m))


def test_negative_control_is_exact_over_integration():
    from openvitac_fm import build
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(3)
        model={'net':build(32,32).eval(),
               'casr':CASR(dim=32,heads=4,fusion='parallel',zero_init_out=False).eval()}
        c,noise,mem,z=torch.randn(2,32),torch.randn(2,16,8),torch.randn(2,64,32),torch.randn(2,16,32)
        cases=specifications(True)
        def generate(name):
            return run_case(model,c,noise,mem,dict(true=z,other=z.flip(0)),torch.tensor([1,0]),
                            cases[name],2,observe=(name=='native'))
        value,stats=generate('native')
        assert torch.equal(value,generate('q_other')[0])
        assert not stats['other_video_tv'].any()
        assert torch.equal(generate('target')[0],generate('q_other_target')[0])
        assert not model['net'].input_proj._forward_hooks
