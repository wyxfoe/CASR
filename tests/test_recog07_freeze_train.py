"""Isolated CPU tests. Never update a weight, open a dataset or submit a real job."""
from pathlib import Path
import hashlib
import random
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import recog07_freeze_train as native
import recog07_freeze_train_resume as cp
import recog07_freeze_train_run as run
from recog07_freeze_train_data import publish, sha


def test_state_hash_sorted_names_and_all_bytes():
    model = torch.nn.Module()
    model.register_buffer("z",torch.tensor([11]))
    model.register_parameter("a",torch.nn.Parameter(torch.ones(2)))
    expected = hashlib.sha256(b"a"+np.ones(2,dtype="f").tobytes()+b"z"+np.array([11],dtype="i8").tobytes())
    assert native.state_hash(model) == expected.hexdigest()


def test_fixed_schedule():
    assert cp.lr(1) == pytest.approx(2e-4/250)
    assert cp.lr(250) == 2e-4 and cp.lr(251) < cp.lr(250)
    assert cp.lr(8000) == pytest.approx(1e-5)
    assert cp.schedule(8000)["next_lr"] is None
    for i in (0,-1,8001,True,4.2):
        with pytest.raises(ValueError):
            cp.lr(i)


@pytest.mark.parametrize("window,mode",[("R4","hybrid"),("D32","query"),("L4","vision"),("L16","loop")])
def test_no_other_keys(window,mode):
    with pytest.raises(ValueError):
        native.config(window,mode)


def test_no_optimizer_without_grant(tmp_path,monkeypatch):
    def reject(*a):
        raise ValueError("no grant")
    monkeypatch.setattr(run.dispatch,"authorize",reject)
    monkeypatch.setattr(run,"load_bank",lambda *a:pytest.fail("bank opened"))
    root = tmp_path/native.PROJECT
    with pytest.raises(ValueError,match="no grant"):
        run.execute(root,"R4","vision",tmp_path/"none")
    assert not (root/"train/R4").exists()


def test_exclusive_key_lock(tmp_path):
    path = tmp_path/"training.lock"
    with run.exclusive(path), pytest.raises(BlockingIOError):
        with run.exclusive(path):
            pytest.fail("concurrent execution")


@pytest.mark.parametrize("field,bad",[("window","R4"),("mode","vision"),("steps",7999),
                                      ("condition_dim",36),("site","input"),("offsets",[-6,-4,-2,0]),
                                      ("no_vq",False),("seed",1)])
def test_reject_stale_but_self_consistent_plan(monkeypatch,field,bad):
    monkeypatch.setattr(native,"source_hashes",lambda:{"test":"ok"})
    monkeypatch.setenv("CASR_GIT_REVISION","b"*40)
    cfg = native.config("L16","query")
    plan = dict(config=cfg,config_sha256=native.fm.digest(cfg),git="b"*40,seed=0,params=native.PARAMS,
                grant_id="c"*32,init_sha256=native.INIT_SHA,source_sha256=native.source_hashes(),stats_sha256="d"*64)
    features = {"stats_sha256":"d"*64}
    native.check_plan(plan,"L16","query",features)
    with pytest.raises(ValueError):
        native.check_plan(dict(plan,init_sha256="f"*64),"L16","query",features)
    cfg[field] = bad
    plan["config_sha256"] = native.fm.digest(cfg)
    with pytest.raises(ValueError):
        native.check_plan(plan,"L16","query",features)


def test_receipt_all_files_and_wrong_policy(tmp_path):
    d = tmp_path/"train/R4/query/s0"
    d.mkdir(parents=True)
    for k in ("manifest.json","policy.pt","progress.jsonl","checkpoint.pt","checkpoint.json",
              "val.npz","eval_val.json","metrics_dim.json","stats.npz"):
        (d/k).write_text(k)
    h = sha(d/"policy.pt")
    publish(d/"completed.json",dict(project=native.PROJECT,task=native.TASK,consumed=True,window="R4",
             mode="query",train_seed=0,scene_seed=None,steps=8000,optimizer_steps=8000,order_sha256=native.ORDER_SHA,
             init_sha256=native.INIT_SHA,policy_sha256=h,sha256=native.file_hashes(d)))
    native.validate_receipt(d,"R4","query",h)
    for w,m,digest in [("L16","query",h),("R4","parallel",h),("R4","query","f"*64)]:
        with pytest.raises(ValueError):
            native.validate_receipt(d,w,m,digest)
    (d/"extra").write_text("new")
    with pytest.raises(ValueError):
        native.validate_receipt(d,"R4","query",h)


def test_predict_native_calls_actual_midpoint_and_normalizes_once(monkeypatch):
    q = torch.arange(18,dtype=torch.float32).reshape(2,9)
    v = torch.ones(2,64,1024,dtype=torch.float16)
    z = torch.ones(2,16,512,dtype=torch.float16)
    norm = dict(cm=torch.ones(9),cs=torch.full((9,),2.),ym=torch.arange(8),ys=torch.full((8,),3.))
    calls = []
    def flow(m,touch,video):
        assert torch.equal(z.float(),touch) and video is v
        def actual(x,t,global_cond):
            calls.append(t[0].item())
            assert torch.equal(global_cond,(q-1)/2)
            return torch.zeros_like(x)
        return actual
    monkeypatch.setattr(native,"readout",flow)
    eps = torch.ones(2,16,8)
    model = torch.nn.Identity().eval()
    y = native.predict_native(model,norm,q,v,z,eps)
    assert len(calls) == 20 and np.allclose(calls,np.arange(20)/20)
    assert torch.equal(y,eps*3+torch.arange(8))
    with pytest.raises(ValueError):
        native.predict_native(model,norm,q.repeat(1,4),v,z,eps)


def test_native_validation_only(tmp_path,monkeypatch):
    ids = np.array([[42,0],[42,1]],dtype="i8")
    y = np.zeros((2,16,8),dtype="f")
    for name,value in (("NTRAIN",0),("NVAL",2),("VAL_IDS",native.array_sha(ids)),("VAL_TARGET",native.array_sha(y))):
        monkeypatch.setattr(native,name,value)
    bank = dict(ids=ids,y=y,norm={},q=torch.zeros(2,9),touch=torch.zeros(2,16,512),video=torch.zeros(2,64,1024))
    monkeypatch.setattr(native,"predict_native",lambda *args:args[-1])
    native.validate_native(torch.nn.Identity(),bank,tmp_path)
    with np.load(tmp_path/"val.npz") as out:
        assert set(out.files) == {"ids","target","native"}
        assert out["native"].shape == (4,2,16,8)
        for draw in range(4):
            np.testing.assert_array_equal(out["native"][draw,1],native.noise(draw,native.TASK,42,1))
    assert set(native.read(tmp_path/"eval_val.json")) == set(native.read(tmp_path/"metrics_dim.json")) == {"native"}


def draws(streams):
    return (torch.randint(native.NTRAIN,(128,),generator=streams[0]),
            torch.randn(128,16,8,generator=streams[1]),torch.rand(128,generator=streams[2]))


def test_resume_roundtrip_without_update(tmp_path,monkeypatch):
    # Synthetic optimizer slots, never call step or backward.
    class Slot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(3))
        def trainable_parameters(self):
            return self.parameters()
    monkeypatch.setattr(torch.optim.AdamW,"step",lambda *a:pytest.fail("update forbidden"))
    model = torch.nn.ModuleDict({"memory":Slot()})
    p = model["memory"].p
    p.grad = torch.zeros_like(p)
    opt = torch.optim.AdamW([p],lr=cp.lr(1),weight_decay=.01,fused=True)
    opt.state[p] = dict(step=torch.tensor(1.),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.ones_like(p))
    plan,norm = {"seed":0},{"cs":torch.ones(9)}
    publish(tmp_path/"manifest.json",plan)
    (tmp_path/"stats.npz").write_bytes(b"fixture")
    streams = cp.generators("cpu")
    seen = cp.Exposure()
    cp.arm(tmp_path,0)
    ix,eps,tau = draws(streams)
    seen.append(ix,eps,tau)
    assert seen.summary()["order_sha256"] == hashlib.sha256(ix.numpy().astype("<i8").tobytes()).hexdigest()
    progress = [dict(first_step=1,step=1,loss=0.,lr=cp.lr(1),streams=seen.summary(),seconds=.5)]
    cp.save(tmp_path,plan,model,opt,norm,streams,seen,progress)
    expected = draws(streams)
    baseline = random.random(),np.random.rand(),torch.rand(1).item()
    copied = cp.Exposure()
    with pytest.raises(ValueError):
        cp.restore(tmp_path,dict(seed=1),model,opt,norm,streams,copied)
    assert cp.restore(tmp_path,plan,model,opt,norm,streams,copied) == progress
    assert baseline == (random.random(),np.random.rand(),torch.rand(1).item())
    actual = draws(streams)
    assert all(torch.equal(x,y) for x,y in zip(actual,expected))
    seen.append(*expected)
    copied.append(*actual)
    assert seen.summary() == copied.summary()
    cp.arm(tmp_path,1)
    with pytest.raises(ValueError,match="later attempted"):
        cp.boundary(tmp_path)
