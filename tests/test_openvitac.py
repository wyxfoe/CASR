"""Small CPU checks of the independent OpenViTac path."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import openvitac_fm as fm
from openvitac_features import video_index, fit_pca
from openvitac_policy import sim_state, sim_targets
from replay_openvitac import initial_windows, rollout
from fetch_openvitac import valid


def demo():
    return np.arange(40, dtype=np.float32)[:,None] * np.ones((1,8),'f')


def test_sim_targets_not_double_shifted():
    a = demo()
    b = a + 1000
    names = ['episode_000005','episode_000008']
    c, y, ids = fm.windows(dict(zip(names,[a,b])), names)
    assert c.shape == (48,32) and y.shape == (48,16,8)
    np.testing.assert_array_equal(c[0,8:],0)
    np.testing.assert_array_equal(y[0],a[1:17])
    np.testing.assert_array_equal(y[23],a[24:])
    np.testing.assert_array_equal(y[24],b[1:17])
    np.testing.assert_array_equal(ids[[0,23,24]],[[5,0],[5,23],[8,0]])
    assert c[10,[0,8,16,24]].tolist() == [10,1,4,8]
    np.testing.assert_array_equal(fm.baselines(c)['linear4'][10], y[10])


def test_sim_causality_short_history_and_sensor_alignment():
    x = demo()
    f = np.tile(np.arange(len(x))[:,None],(1,4)).astype('f')
    name = 'episode_000001'
    before = fm.windows({name:x},[name],{name:f})
    x[5:] *= -1
    f[5:] *= -1
    after = fm.windows({name:x},[name],{name:f})
    np.testing.assert_array_equal(before[0][:5],after[0][:5])
    assert before[0][4,-1] == 4
    assert not np.array_equal(before[1][4],after[1][4])
    indices, lookup = video_index(40,4)
    assert np.all(indices[lookup] <= np.arange(40)[:,None])
    assert indices[lookup[11]].tolist()==[2,4,6,8]
    assert indices[lookup[0]].tolist()==[0,0,0,0]


def test_episode_split_and_train_only_projection():
    names = [f'episode_{i:06d}' for i in range(100)]
    s = fm.split_episodes(names[::-1])
    assert [len(s[p]) for p in ('train','val','test')] == [80,10,10]
    assert set(sum(s.values(),[])) == set(names)
    assert s == fm.split_episodes(names)
    x = np.random.default_rng(1).normal(size=(100,6))
    m,p,r = fit_pca(x[:80],3)
    np.testing.assert_allclose(m,x[:80].mean(0),atol=1e-6)
    np.testing.assert_allclose(p.T @ p,np.eye(3),atol=1e-6)
    assert 0 < r < 1


def test_sim_mse_before_root_and_gripper_separate():
    y = np.zeros((2,16,8),'f')
    p = np.stack([y+1,y-1])
    p[:,:,:,7] = .25
    r = fm.scores(p,y)
    assert r['joint']['chunk'] == r['joint']['t1'] == 1
    assert r['gripper']['chunk'] == .25
    with pytest.raises(ValueError):
        fm.scores(p[:,:,:8],y)


def test_original_flow_transformer_can_distinguish_slots_and_examples():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            model = fm.build(32,width=32)
            c = torch.randn(2,32)
            x = torch.randn(2,16,8)
            z = torch.randn_like(x)
            t = torch.tensor([.2,.7])
            loss = fm.loss(model,c,x,z,t)
            loss.backward()
            assert torch.isfinite(loss) and model.input_proj.weight.grad.abs().sum() > 0
            model.eval()
            a = fm.sample(model,c,z,2)
            b = fm.sample(model,c[:1],z[:1],2)
            torch.testing.assert_close(a[0],b[0],atol=1e-4,rtol=1e-4)
            assert a.shape == (2,16,8)
            assert not torch.allclose(a[:,0],a[:,1])
    finally:
        torch.set_num_threads(old)


def test_sim_free_running_replay_uses_no_future_measurements():
    x = np.vstack((demo(),demo()+40))
    name = 'episode_000005'
    h, true, ids = initial_windows({name:x},[name],48)
    assert ids[:,1].tolist()==[0,8,16,24]
    np.testing.assert_array_equal(true[0],x[1:49])
    calls = []
    def predict(c):
        calls.append(c.copy())
        return c[:,None,:8]+np.arange(1,17)[None,:,None]*2
    result = rollout(h,48,8,predict)
    assert len(calls)==6 and calls[1][0,0] == 16
    assert result[0,-1,0]==96
    assert not np.array_equal(result,true)


def test_panda_jaw_conversion_and_limit():
    now = np.arange(8,dtype='f')
    now[-1] = .02
    a = sim_state(now)
    assert a[-1] == pytest.approx(.5)
    np.testing.assert_allclose(sim_targets(a),now)
    a[-1]=2.
    assert sim_targets(a)[-1] == pytest.approx(.039)
    with pytest.raises(ValueError):
        sim_state(np.array([np.nan]*8))


def test_verified_download_hash():
    import hashlib
    x = b'abc'
    m = dict(size=3,lfs=dict(oid=hashlib.sha256(x).hexdigest()))
    assert valid(x,m)
    assert not valid(b'abd',m)
    assert valid(x,dict(size=3,oid=hashlib.sha1(b'blob 3\0abc').hexdigest()))


@pytest.mark.parametrize('fusion', ['vision', 'query', 'parallel', 'hybrid'])
def test_original_readout_is_scoped_and_preserves_forward(fusion):
    from openvitac_readout import bind_velocity
    from tacloop.casr import CASR
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        net = fm.build(32, width=32)
        parts = torch.nn.ModuleDict({'net': net, 'casr': CASR(dim=32, fusion=fusion)})
        h = torch.randn(2,16,8)
        tau = torch.tensor([.2,.6])
        c = torch.randn(2,32)
        z = torch.randn(2,16,32,requires_grad=True)
        v = torch.randn(2,64,32,requires_grad=True)
        ref = net(h,tau,c)
        velocity = bind_velocity(parts,z,v)
        torch.testing.assert_close(velocity(h,tau,c),ref,rtol=0,atol=0)
        with torch.no_grad():
            parts['casr'].out.weight.copy_(torch.eye(32))
        x = velocity(h,tau,c)
        assert not torch.allclose(x,ref)
        x.square().mean().backward()
        assert v.grad.abs().sum() > 0
        if fusion in ('query','parallel','hybrid'):
            assert z.grad.abs().sum() > 0
        else:
            assert z.grad is None or z.grad.abs().sum() == 0
        assert not net.input_proj._forward_hooks
        torch.testing.assert_close(net(h,tau,c),ref,rtol=0,atol=0)


def test_video_selection_changes_only_when_touch_enters_query():
    """One velocity call. Keep the actions and video fixed while swapping touch."""
    from tacloop.casr import CASR
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        h, z, m = torch.randn(2,16,32), torch.randn(2,16,32), torch.randn(2,64,32)
        for mode in ('vision', 'parallel', 'query', 'hybrid'):
            net = CASR(dim=32, fusion=mode, zero_init_out=False).eval()
            y, a = net(h, z, m, return_attn=True)
            ys, b = net(h, z.flip(0), m, return_attn=True)
            assert torch.equal(a['video'], b['video']) == (mode in ('vision', 'parallel'))
            assert torch.equal(y, ys) == (mode == 'vision')
            assert net.uses_tactile_residual == (mode in ('parallel', 'hybrid'))


def test_matched_readouts_reject_unpaired_configs_and_code(tmp_path):
    from summarize_openvitac import check_readouts, enum_versions
    cache = tmp_path/'complete.json'
    cache.write_text('{}')
    run = dict(params=100, iterations=10, seed=0, train_used=['episode_1'],
               feature_sha256=fm.sha(cache), split_sha256='A', data_sha256='B',
               eval_seeds=[0,1], device='cpu', torch='2', target='state', sampling='uniform')
    hashes = sorted(enum_versions('train_openvitac.py'))
    assert len(hashes) == 3
    runs = {mode:dict(run, config=dict(batch=8,readout=mode),
                      source_sha256={'train_openvitac.py':hashes[i]})
            for i, mode in enumerate(('parallel','hybrid'))}
    check_readouts(runs,tmp_path)
    runs['hybrid']['config']['batch'] = 16
    with pytest.raises(ValueError,match='configuration'):
        check_readouts(runs,tmp_path)
    runs['hybrid']['config']['batch'] = 8
    runs['hybrid']['source_sha256']['train_openvitac.py'] = 'changed'
    with pytest.raises(ValueError,match='source'):
        check_readouts(runs,tmp_path)


def test_shared_loop_adapter_delegates_to_existing_model():
    from openvitac_readout import bind_velocity
    from tacloop.looped_dit import LoopedFlowTransformer
    net = LoopedFlowTransformer(8,32,dim=32,n_loops=4,read_mode='fixed',fusion='query')
    with torch.no_grad():
        net.out_proj.weight.normal_()
    net.eval()
    x,t,c = torch.randn(2,16,8),torch.rand(2),torch.randn(2,32)
    z,v = torch.randn(2,16,32),torch.randn(2,64,32)
    fn = bind_velocity({'net':net},z,v)
    torch.testing.assert_close(fn(x,t,c),net(x,t,z,v,c),rtol=0,atol=0)
