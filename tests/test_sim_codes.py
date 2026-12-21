"""Paired simulation representation and task-count controls."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from casr_crossed_data import STEPS
from openvitac_fm import TASKS
from recode_crossed import local_codes
from report_codes_crossed import check_structural_nulls
from report_sim_codes import Paired, aggregate, describe, errors, grid, usage
from sim_touch_codes import (BS, SEEDS, code_stats, draws, encode, expand_tokens,
                             history_index, make_model, tactile_batch, token_positions)
from train_codes_crossed import collision
from train_sim_codes import SERIES, augment, cases, minibatch, streams, tag
from scripts.train_policy import FrozenTactileTokenizer


def test_ablation_checks_apply_only_to_disabled_paths():
    a,b = np.array([1.]),np.array([2.])
    paths = dict(native=a,query=b,residual=b,touch=a+b)
    check_structural_nulls(paths,'hybrid')
    for mode in ('vision','parallel','query'):
        with pytest.raises(AssertionError):
            check_structural_nulls(paths,mode)
    check_structural_nulls({**paths,'touch':b,'query':a},'parallel')
    check_structural_nulls({**paths,'touch':b,'residual':a},'query')
    check_structural_nulls(dict.fromkeys(paths,a),'vision')
    with pytest.raises(ValueError):
        check_structural_nulls(paths,'unknown')


def test_causal_and_episode_local_history():
    a = history_index(75,10)
    assert a.shape==(59,32)
    np.testing.assert_array_equal(a[0],np.full(32,10))
    np.testing.assert_array_equal(a[:,-1],np.arange(10,69))
    assert a.min()==10 and a.max()+16==84
    frames = torch.arange(90*2).view(90,2,1,1).expand(90,2,28,16)
    x = tactile_batch(frames,a[[0,31]])
    np.testing.assert_array_equal(x[:,0,0,0,0],[20,21,20,21])
    np.testing.assert_array_equal(x[:,-1,0,0,0],[20,21,82,83])


def test_frozen_temporal_encoder_and_positions_match_original():
    torch.manual_seed(5)
    model = make_model('cpu')
    x = torch.randn(2,32,1,28,16)*.1
    with pytest.raises(ValueError):
        encode(model,x,True)
    model.eval()
    before = model['vq'].codebook.clone()
    frames = x.reshape(1,2,32,28,16).repeat_interleave(8,-1).repeat_interleave(8,-2)
    for quantized in (False,True):
        ck = {k:m.state_dict() for k,m in model.items()}
        ck.update(no_vq=not quantized,rest=torch.zeros(1,2,1,1,28,16),scale=1.)
        reference = FrozenTactileTokenizer(ck).encode_tactile(frames)
        views, idx = encode(model,x,quantized)
        q = views['vq' if quantized else 'ae']
        result = expand_tokens(q.reshape(1,16,64),token_positions('cpu'))
        torch.testing.assert_close(result,reference,atol=1e-5,rtol=1e-5)
        z = views['vq' if quantized else 'post']
        torch.testing.assert_close(z,before[idx])
    torch.testing.assert_close(before,model['vq'].codebook,rtol=0,atol=0)


def test_encoder_stream_pairing_and_exclusion_of_validation():
    data = {t:dict(x=torch.arange(50)[:,None,None,None].expand(50,2,28,16),
                   idx=torch.arange(50)[:,None].expand(50,32),ntrain=30) for t in TASKS}
    # The shared and single task batches consume the same stream per task.
    full = list(draws(data,1,2,4))
    for i,t in enumerate(TASKS):
        separate = list(draws({t:data[t]},1,0,4))
        for step,x in full:
            assert x.max()<30
            torch.testing.assert_close(x[i*BS*2:(i+1)*BS*2],separate[step][1])


def test_policy_grid_rng_and_task_identity():
    all_fits = list(grid(SERIES,True))
    assert len({tag(tasks,enc,m,v)+str(s) for tasks,enc,m,v,s in all_fits})==len(all_fits)==93
    sizes = Counter(len(tasks) for tasks,e,m,v,s in all_fits
                    if m=='query' and e=='shared' and v in ('ae','vq'))
    assert sizes=={1:18,2:18,3:6}
    b = dict(nt=32,c=torch.randn(40,32),y=torch.randn(40,16,8),touch=torch.randn(40,2,8),
             lut=torch.stack([torch.arange(40),torch.arange(40)],1),video=torch.randn(40,4,8))
    before = {}
    for t in TASKS:
        c = augment(b['c'],t)
        torch.testing.assert_close(c[:,:32],b['c'])
        assert c.shape==(40,35) and torch.all(c[:,32:].sum(1)==1)
        assert torch.all(c[:,32+TASKS.index(t)]==1)
        before[t] = minibatch(b,streams(t,2,'cpu'),'cpu')
    assert not torch.equal(before[TASKS[0]][-1],before[TASKS[1]][-1])
    for t in reversed(TASKS):
        for expected,actual in zip(before[t],minibatch(b,streams(t,2,'cpu'),'cpu')):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_balanced_usage_and_collisions_count_unique_geometries():
    a = np.zeros((3,64))
    a[np.arange(3),np.arange(3)] = [100,200,20]
    u = usage(a)
    assert u['active_union']==3 and u['active_all']==0
    assert np.isclose(u['task_information_bits'],np.log2(3))
    assert np.isclose(code_stats(a.sum(0))['dominant'],200/320)
    h = np.zeros((2,2,2,STEPS,16),dtype=int)
    h[1,:,1,0,:3] = 7
    q = collision(h.reshape(-1,16))
    assert q['differing_tokens']==[0,3] and q['identical']==1
    assert sum(q['usage']['counts'])==64
    h[1,0,1,0,0] = 8
    with pytest.raises(AssertionError):
        collision(h.reshape(-1,16))


def test_adaptation_never_fits_validation_vectors():
    z = np.random.default_rng(5).normal(size=(24,16,512)).astype('f')
    q,i,c = local_codes(z,18,1,'cpu')
    z[18:] = 500
    q2,i2,c2 = local_codes(z,18,1,'cpu')
    np.testing.assert_array_equal(q[:18],q2[:18])
    np.testing.assert_array_equal(i[:18],i2[:18])
    np.testing.assert_array_equal(c,c2)
    assert c.shape==(64,64)


def test_crossed_seed_episode_resampling_and_no_mean_prediction():
    y = np.zeros((3,16,8))
    e = errors(np.stack([y-.002,y+.002]),y)
    np.testing.assert_allclose(e[:,0],4.)
    np.testing.assert_allclose(e[:,1],.002**2)
    a = np.broadcast_to(e,(3,3,2)).copy()
    a[:,2] *= 4
    p = Paired({'test':np.array([2,2,3])},n=100)
    rmse = p.rmse('test',a)
    np.testing.assert_allclose(rmse[0,0],np.sqrt(8))
    np.testing.assert_allclose(p.rmse('test',4*a),2*rmse)
    np.testing.assert_allclose(describe(rmse-rmse)['joint_mrad']['ci95'],[0,0])
    assert set(np.round(rmse[4:,0],8))=={2.,4.,round(np.sqrt(8),8)}


def test_equal_task_average_pairs_and_signed_interaction():
    banks,models = {},{}
    for i,t in enumerate(TASKS):
        n = (i+1)*4
        banks[t] = dict(ids=np.repeat(np.arange(n)[:,None],2,1),nt=2,cond=np.zeros((n,32)),
                        target=np.ones((n,16,8)))
    for tasks,enc,m,v,s in grid(SERIES,True):
        if s!=0:
            continue
        for t in tasks:
            for case in cases(m):
                rmse = 1+TASKS.index(t)+(len(tasks) if v=='vq' else 0)
                if len(tasks)==2:
                    rmse += TASKS.index(next(u for u in tasks if u!=t))
                models[(tag(tasks,enc,m,v),t,case)] = np.full(
                    (len(SEEDS),len(banks[t]['ids'])-2,2),rmse**2,dtype='d')
    a,c,_ = aggregate(banks,models,True)
    assert a['macro']['3_query_ae']['rmse']['joint_mrad']['mean']==2.
    assert a[TASKS[0]]['2_query_ae']['rmse']['joint_mrad']['mean']==2.5
    assert c['macro']['vq_gap_3_minus_1']['joint_mrad']['mean']==2.
    assert c['macro']['vq_gap_shared_minus_specialist']['joint_mrad']['mean']==0.
