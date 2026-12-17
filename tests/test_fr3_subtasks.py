"""Coverage, leakage, factorization and uncertainty tests for the two studies."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from casr_crossed_data import PER_GROUP, STEPS
from fr3_subtasks import TASKS, VIDEO, frame_ids, layout, numeric, partitions, segment
from report_fr3_subtasks import errors, paired
from probe_casr_crossed import intervene, plate_mask
from train_casr_crossed import COMPONENTS, ORIGINAL_TRAINER, pair_origins, switches, verify_plan
from train_fr3_subtasks import cases, velocity
from tacloop.casr import CASR


def test_all_three_switches_at_fixed_quartets():
    conditions = [c for c in COMPONENTS if c!="iid_zero"] + ["factorial"]
    assert len({switches(c) for c in conditions})==8
    initial = torch.arange(128)*STEPS
    noise = torch.randn(128,16,8)
    time = torch.linspace(.01,.99,128)
    for case in conditions+["iid_zero","fm"]:
        i,z,t = initial.clone(),noise.clone(),time.clone()
        n = pair_origins(i,z,t,case)
        group,zero,share,contrast = switches(case)
        if group:
            assert torch.equal(i[:32].view(-1,4)%PER_GROUP,(torch.arange(4)*STEPS).expand(8,4))
        else:
            assert torch.equal(i,initial)
        assert n==(32 if contrast else 0)
        assert torch.equal(z[:32],noise[:32:4].repeat_interleave(4,0) if share else noise[:32])
        assert torch.equal(t[:32],torch.zeros(32) if zero else time[:32])
        for a,b in ((i,initial),(z,noise),(t,time)):
            assert torch.equal(a[32:],b[32:])


def test_legacy_check_allows_only_pinned_trainer_on_legacy_config():
    key = "scripts/train_casr_crossed.py"
    plan = dict(config={"site":"input","objective":"fm"},source_sha256={key:"new","data":"identical"})
    record = dict(**plan)
    record["source_sha256"] = {key:ORIGINAL_TRAINER,"data":"identical"}
    verify_plan(record,plan)
    record["source_sha256"]["data"]="not the same"
    with pytest.raises(ValueError):
        verify_plan(record,plan)
    record["source_sha256"]["data"]="identical"
    plan["config"]["objective"]="iid_zero"
    with pytest.raises(ValueError):
        verify_plan(record,plan)


def test_no_cross_subtask_context_or_target():
    split = partitions()
    assert list(map(len,split.values()))==[174,22,22] and len(set(sum(split.values(),[])))==218
    bounds = [0,167,448,619,848]
    table = layout({"bounds":bounds})
    for j,(a,b) in enumerate(zip(bounds,bounds[1:])):
        t = table[table[:,0]==j,1]
        assert np.array_equal(t,frame_ids(a,b))
        assert np.all(t%8==7)
        assert np.all(t-31>=a) and np.all(t+16<b)
        assert (t[:,None]+np.asarray(VIDEO)).min()>=a and max(VIDEO)==0
    q = np.arange(900.)[:,None]*np.ones((1,8))
    tx = numeric({"state":q,"action":q+2},table[:,1])
    np.testing.assert_array_equal(tx["condition"][:,0],table[:,1])
    np.testing.assert_array_equal(tx["condition"][:,24],8)
    np.testing.assert_array_equal(tx["target"][:,0,0],table[:,1]+3)
    np.testing.assert_array_equal(tx["target"][:,-1,0],table[:,1]+18)
    np.testing.assert_array_equal(tx["anchor"][:,0],table[:,1]+2)


def test_boundaries_with_repeated_cap_turns_and_incomplete_gauze():
    p = np.zeros((1050,6))
    q = np.ones((1050,8))
    for a,b,x,y,z,g in [(0,100,.67,.1,.43,1),(100,155,.52,.05,.24,.25),
                        (155,200,.52,.05,.24,.9),(200,265,.52,.05,.24,.25),
                        (265,350,.55,-.05,.17,.85),(350,405,.68,.1,.36,.2),
                        (405,477,.67,.1,.49,.2),(477,610,.52,.04,.36,.2),
                        (610,690,.54,.04,.48,.3),(690,775,.64,-.02,.38,.18),
                        (775,855,.68,.1,.36,.9),(855,928,.62,0,.16,.12),
                        (928,980,.72,0,.26,.18),(980,1050,.72,0,.26,.85)]:
        p[a:b,:3] = (x,y,z)
        q[a:b,7] = g
    c,events,reason = segment(p,q)
    assert reason=="ok" and c==[0,277,610,787,1050]
    assert events["box_release"]==980 and len(TASKS)==4
    short,_,reason = segment(p[:969],q[:969])
    assert short==c[:-1] and reason=="box_release"
    assert not np.any(layout({"bounds":short})[:,0]==3)


def test_branch_substitutions_and_scalar_controls():
    assert cases("state")==["native"]
    assert cases("query")==["native","video","query"]
    assert cases("touch")==["native","direct"]
    assert set(cases("hybrid"))=={"native","query","direct","video"}
    class Memory:
        def project(self,x):
            return x
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity()])
        def forward(self,x,t,global_cond):
            return self.transformer_blocks[0](x)
    torch.manual_seed(0)
    m = dict(net=Net(),memory=Memory(),casr=CASR(dim=16,heads=2,zero_init_out=False,fusion="hybrid").eval())
    b = dict(nt=2,match=torch.tensor([0,1]),video=torch.randn(4,4,16),touch=torch.randn(4,2,16))
    h = torch.randn(2,8,16)
    inputs = (h,None,None)
    result = {k:velocity(m,"hybrid",b,torch.tensor([2,3]),k)(*inputs) for k in cases("hybrid")}
    for k in ("query","direct","video"):
        assert not torch.allclose(result[k],result["native"])
    assert not torch.allclose(result["query"],result["direct"])
    assert len(m["net"].transformer_blocks[0]._forward_hooks)==0


def test_loop_mask_respects_positional_argument_and_cleanup():
    torch.manual_seed(91)
    layer = CASR(dim=16,heads=2,fusion="query",zero_init_out=False).eval()
    h,z,mem = (torch.randn(2,n,16) for n in (16,16,64))
    side = torch.tensor([0,1])
    gold = layer(h,z,mem,plate_mask(side))
    with intervene(layer,mem,side,"mask_goal"):
        torch.testing.assert_close(layer(h,z,mem,None),gold)
        torch.testing.assert_close(layer(h,z,mem),gold)
    assert not layer._forward_pre_hooks


def test_point_estimate_averages_squares_including_all_draws():
    y = np.zeros((3,16,8))
    p = np.stack([y+.002,y-.002])
    d = errors(p,y)
    np.testing.assert_allclose(d[:,0],4.)
    np.testing.assert_allclose(d[:,1],.002**2)
    a = np.broadcast_to([4.,4.,16.],(3,3))
    q = paired(a,a/4,np.array([1,1,2]))
    assert q["gain_pct"]==50 and q["episodes"]==2 and q["mse_diff"]==6.
    assert q["gain_pct_ci95"]==[50.,50.]
