"""The crossed task must require both modalities before the first carry command."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from casr_crossed_data import PER_GROUP, STEPS, paired_indices, visible, windows
from collect_casr_crossed import canonical, design, geometry
from openvitac_fm import build, ORIG
from openvitac_readout import bind_velocity
from tacloop.casr import CASR
from train_casr_crossed import bind, direction, eval_noise, first_and_later, first_score
from train_casr_crossed import BATCH, cross_component, pair_origins
from report_casr_crossed import combine, crossed_interval
from probe_casr_crossed import attention_stats, intervene, plate_mask


def test_key_and_value_exchange_preserve_native_computation():
    torch.manual_seed(98)
    layer = CASR(dim=32,heads=4,fusion="query",zero_init_out=False).eval()
    h = torch.randn(4,16,32)
    z = torch.randn(4,16,32)
    mem = torch.randn(4,64,32)
    other = mem[[2,3,0,1]]
    sides = torch.tensor([0,1,1,0])
    baseline = layer(h,z,mem)
    with intervene(layer,other,sides,"both"):
        swapped = layer(h,z,mem)
    torch.testing.assert_close(swapped,layer(h,z,other),atol=0,rtol=0)
    for k in ("key","value","mask_goal","mask_foil","mask_both"):
        with intervene(layer,other,sides,k):
            assert not torch.allclose(baseline,layer(h,z,mem))
        torch.testing.assert_close(baseline,layer(h,z,mem),atol=0,rtol=0)
    assert torch.all(plate_mask(sides).sum(-1)==60)
    a = (~plate_mask(sides)).float()[:,None,None,:]/4
    b = (~plate_mask(1-sides)).float()[:,None,None,:]/4
    attn = attention_stats(a,b,sides)
    torch.testing.assert_close(attn,torch.tensor([[1.,1.,0.,2.]]).repeat(4,1))


def test_group_aggregate_keeps_noise_and_geometry_distinct():
    first = np.zeros((12,16,8))
    first[:,:,0] = np.tile([-1,1,1,-1],3)[:,None]
    opposite = first[np.arange(len(first))^2]
    from train_casr_crossed import CASES
    runs = []
    for seed in range(3):
        p = np.stack([first,first,opposite,opposite])
        runs.append({key:p.copy() for key in CASES})
    summary,mse = combine(runs,first)
    assert mse.shape == (3,3)
    assert summary["native"]["correct"] == summary["native"]["all_four"] == .5
    assert crossed_interval(mse-mse)["crossed_ci95"] == [0.,0.]
    assert summary["query"]["excess"]["by_geometry"] == [0.,0.,0.]


def test_orthogonal_mass_and_location_component():
    idx = torch.arange(BATCH)*STEPS
    eps = torch.randn(BATCH,16,8)
    tau = torch.rand(BATCH)
    before = (idx.clone(),eps.clone(),tau.clone())
    n = pair_origins(idx,eps,tau)
    assert n == 32 and torch.all(tau[:n]==0)
    assert torch.equal(eps[:n:4],eps[3:n:4])
    for a,b in zip((idx,eps,tau),before):
        assert torch.equal(a[n:],b[n:])
    additive = torch.tensor([2.,5.,6.,9.])
    interaction = torch.tensor([1.,-1.,-1.,1.])
    assert cross_component(additive).item()==0
    assert cross_component(additive+interaction).item()==1
    assert cross_component(eps[:n]).abs().max()==0


def test_group_isolation():
    splits = design()
    assert list(map(len,splits.values())) == [24,3,3]
    assert len(set(sum(splits.values(),[]))) == 30
    assert geometry("g16") != geometry("g03")
    keys = np.arange(PER_GROUP*3)
    layout,mass = paired_indices(keys)
    assert np.array_equal(paired_indices(layout)[0],keys)
    assert np.array_equal(paired_indices(mass)[1],keys)
    for other in layout,mass:
        np.testing.assert_array_equal(keys//PER_GROUP,other//PER_GROUP)
        np.testing.assert_array_equal(keys%STEPS,other%STEPS)
    assert (layout != mass).all()


def test_physical_target_not_future_state():
    q = np.zeros((80,8),"f")
    q[:,0] = np.arange(80)
    q[:,7] = .002
    u = q.copy()
    u[:,0] *= 2
    u[:,7] = .004
    z = np.broadcast_to(np.arange(80)[:,None,None,None],(80,2,28,16))
    c,y,pads = windows(q,u,z)
    assert c[0,0] == 31 and c[0,8] == 1 and c[0,24] == 8
    assert c[0,7] == pytest.approx(.05)
    assert y[0,0,0] == 64 and y[-1,-1,0] == 158
    assert y[0,0,7] == pytest.approx(.1)
    assert pads[0,:,0,0,0].tolist() == list(range(32))
    np.testing.assert_allclose(canonical(np.arange(9), [1,2,3,4,5,6,7,8,0]), [1,2,3,4,5,6,7,4])


def test_empty_or_incorrect_render_is_rejected():
    rgb = np.zeros((4,2,256,256,3),dtype="u1")
    assert not visible(rgb,0)
    rgb[:,0,215:235,70:95] = rgb[:,1,0:60,155:205] = (210,205,25)
    rgb[:,0,215:235,145:175] = rgb[:,1,0:60,20:60] = (10,190,185)
    assert visible(rgb,0) and not visible(rgb,1)
    assert visible(rgb[:,:,:,::-1],1)
    rgb[1,0] = 0
    assert not visible(rgb,0)


def test_paired_gaussian_and_balanced_sampler():
    z = eval_noise(2*PER_GROUP,"cpu",7).reshape(2,4,STEPS,16,8)
    assert torch.equal(z[:,0],z[:,3]) and not torch.equal(z[0],z[1])
    assert not torch.equal(z[:,:,0],z[:,:,1])
    idx = first_and_later(2*PER_GROUP,torch.Generator().manual_seed(4),"cpu")
    assert ((idx%STEPS)==0).sum() == len(idx)//2
    assert int(idx.max()) < 2*PER_GROUP


def test_matched_direction_scoring():
    y = np.zeros((4,16,8))
    y[:, :,0] = np.array([-1,1,1,-1])[:,None]
    opposite = y[[2,3,0,1]]
    np.testing.assert_array_equal(direction(y,y,opposite),np.ones(4))
    np.testing.assert_array_equal(direction(opposite,y,opposite),-np.ones(4))
    scores = first_score(np.stack([y,opposite]),y)
    assert scores["correct"] == .5 and scores["both_layouts"] == .5
    static = np.concatenate([y[:2],y[:2]])
    scores = first_score(static[None],y)
    assert scores["correct"] == .5 and scores["both_layouts"] == 0
    with pytest.raises(ValueError):
        direction(y,y,y)


@pytest.mark.skipif(not (ORIG/"roboverse_learn").exists(),reason="requires original FM-DiT")
def test_exact_adapter_and_conditioned_first_read():
    torch.manual_seed(13)
    model = nn.ModuleDict(dict(net=build(32,width=32),casr=CASR(dim=32,heads=4,
                          fusion="hybrid",zero_init_out=False))).eval()
    z,mem = torch.randn(2,16,32),torch.randn(2,64,32)
    x = torch.randn(1,16,8).repeat(2,1,1)
    tau = torch.zeros(2)
    c = torch.randn(2,32)
    before = bind_velocity(model,z,mem)(x,tau,c)
    seen = []
    hook = model["casr"].register_forward_pre_hook(lambda m, inputs: seen.append(inputs[0].clone()))
    try:
        at_input = bind(model,"input",z,mem)(x,tau,c)
        after = bind(model,"block1",z,mem)(x,tau,c)
    finally:
        hook.remove()
    torch.testing.assert_close(before,at_input,rtol=0,atol=0)
    torch.testing.assert_close(seen[0][0],seen[0][1])
    assert not torch.allclose(seen[1][0],seen[1][1])
    assert not torch.allclose(at_input,after)
    assert not model["net"].input_proj._forward_hooks
    assert not model["net"].transformer_blocks[0]._forward_hooks
    after.square().mean().backward()
    assert model["casr"].q_vid.weight.grad.abs().sum() > 0
