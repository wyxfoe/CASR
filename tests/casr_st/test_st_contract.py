"""Service/weights and active paths must bind the visual input contract."""
from pathlib import Path
import numpy as np
import pytest
import torch


@pytest.fixture
def spec(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    from scripts.casr_st import spec
    return spec


def test_no_extra_jobs_and_unique_configs(spec):
    from scripts.casr_st.protocol import grid
    train, roll = grid({"run_id":"st44_45_20261230_022604"})
    assert len(train) == len({x["config_hash"] for x in train}) == 15
    assert len(roll) == len({x["config_hash"] for x in roll}) == 300
    assert {r["mode"] for r in roll[:5]} == set(spec.PARENT)
    for item in train:
        rows = [r for r in roll if r["train_hash"] == item["config_hash"]]
        assert all(r["mode"] == item["mode"] and r["train_seed"] == item["train_seed"] for r in rows)
        assert tuple(r["scene_id"] for r in rows) == spec.SCENES


@pytest.mark.parametrize("m,s,c", [("V",0,9000),("NH",0,None),("NF",1,None),("D_SHORT",0,9000),
                                   ("NF_CUR",0,9000),("V_SHORT",True,9003),("NF_SHORT",1,9005)])
def test_reject_outside_scope(spec,tmp_path,m,s,c):
    from scripts.casr_st.protocol import check
    with pytest.raises(ValueError,match="outside supplement"):
        check(tmp_path, "recog07", m, s, c)


def test_original_scale_gate(spec):
    from scripts.casr_st.replay import difference
    a = np.zeros((3,16,8))
    b = a.copy()
    b[2,15,6], b[1,3,7] = .005,.05
    assert difference(a,b)["grip_max"] == .05
    for i in (6,7):
        b1 = b.copy()
        b1[:,:,i] += 1e-6
        with pytest.raises(ValueError):
            difference(a,b1)


def test_strict_worker_proof(spec, tmp_path):
    from scripts.casr_st.gates import check_release
    from adaptive_plan import emit, encoded, sha
    p = tmp_path/"control"/"protocol.json"
    p.parent.mkdir()
    emit(p,encoded({"training_revision":"r","banks":{"long":"a","short":"b"}}))
    m = "NF_SHORT"
    proof = dict(task=spec.TASK,mode=m,seed=0,**spec.config(m),revision="r",train_revision="r",
                 protocol_sha256=sha(p),bank_sha256="b",valid=True,mixed=dict(valid=True,observer_exact=True),
                 rows=[dict(t=t,valid=True,exact_singleton=True,arm_max_mrad=4,grip_max=.01) for t in (0,4,52)])
    check_release(tmp_path,m,0,proof)
    for field,bad in (("revision","s"),("bank_sha256","a"),("parent_mode","D"),("visual_sampling","long"),
                      ("spatial_rule","avg"),("ablation_id","NF_SPAVG"),("train_revision","t")):
        with pytest.raises(ValueError):
            check_release(tmp_path,m,0,{**proof,field:bad})


def test_cross_load_same_shape(spec,tmp_path,monkeypatch):
    import scripts.casr_st.gates as g
    from adaptive_train import HASH_FILES
    from adaptive_plan import emit, encoded, sha
    m = "V_SHORT"
    p = tmp_path/"control"/"protocol.json"
    p.parent.mkdir()
    emit(p,encoded(dict(training_revision="r",source_manifest="src",split_sha256="sp",
                        banks=dict(short="s",long="l"),sensor_sha256="c")))
    meta = tmp_path/"train"/spec.TASK/(m+"_s0")/"manifest.json"
    meta.parent.mkdir(parents=True)
    identity = dict(task=spec.TASK,mode=m,seed=0,**spec.config(m),readout=spec.config(m),
                    source_manifest="src",split_sha256="sp",init_tensors={},git="r",cache_sha256="s",
                    sensor_sha256="c",config_hash="cfg",protocol_sha256=sha(p),
                    source_sha256={**{f:sha(g.ROOT/f) for f in HASH_FILES},**g.extra_sources()})
    emit(meta,encoded(identity))
    done = dict(identity,sha256={"manifest.json":sha(meta)})
    monkeypatch.setattr(g,"reference",lambda *args: {"init_tensors":{}})
    monkeypatch.setattr(g,"check_terminal",lambda *args: None)
    def test(payload):
        g.check_payload(tmp_path,m,0,dict(config_hash="cfg"),done,payload)
    test(identity)
    for wrong in (spec.config("V_SPAVG"),dict(cache_sha256="l"),dict(mode="V_SPAVG"),
                  dict(readout=spec.config("V_SPAVG")),dict(spatial_rule="avg")):
        with pytest.raises(ValueError,match="ablation identity"):
            test({**identity,**wrong})


def test_mixed_wire_rejects_same_parent(spec):
    import adaptive_client as wire
    packet = dict(rgb=np.zeros((17,2,256,256,3),np.uint8),length=4,state=np.zeros(9,np.float32))
    meta,data,_=wire.encode_packet(packet,"V_SHORT",set())
    with pytest.raises(ValueError,match="specification"):
        wire.decode_packet(meta,data,"V_SPAVG",{})


@pytest.mark.parametrize("m", ("V_SPAVG","D_SPAVG","NF_SPAVG","V_SHORT","NF_SHORT"))
def test_exact_parent_channels_and_active_paths(spec,m):
    import adaptive_policy as policy
    import adaptive_check as check
    import openvitac_fm as fm
    model=policy.make_policy(m,spec.TASK,0,"cpu")
    p=spec.PARENT[m]
    base=policy.make_policy(p,spec.TASK,0,"cpu")
    assert policy.tensor_hashes(model.state_dict()) == policy.tensor_hashes(base.state_dict())
    assert sum(t.numel() for t in model.parameters()) == spec.PARAMETERS[p]
    assert policy.fields(m) == policy.fields(p)
    feats,c,x,eps,t = check.synthetic(torch.device("cpu"))
    u,h = model["memory"](feats["current"],feats["past"])
    with torch.no_grad():
        u0,h0 = base["memory"](feats["current"],feats["past"])
        assert torch.equal(u,u0)
        assert torch.equal(h,h0) == (spec.SAMPLING[m] == "short")
        if spec.SPATIAL[m] == "avg":
            slots=h.view(3,2,2,16,512)-model["memory"].pos_emb
            torch.testing.assert_close(slots,slots[:,:,:,:1].expand_as(slots))
        torch.nn.init.normal_(model["casr"].out.weight,std=.01)
    obs={}
    f={k:feats[k] for k in policy.fields(m)}
    f["past"].requires_grad_()
    loss=fm.loss(policy.velocity(model,f,obs),c,x,eps,t)
    loss.backward()
    check.routes(m,obs)
    expected=obs["c"][0]
    if p=="D":
        expected=expected+obs["gf"][0]*obs["f"][0]
    assert torch.equal(obs["y"][0],expected)
    assert not f["past"].grad[0].any() and f["past"].grad[1:].abs().sum()>0
    assert obs["delta"].abs().sum()>0
    model.input_spec["visual_sampling"]="invalid"
    with pytest.raises(ValueError,match="input channels"):
        policy.velocity(model,f)
    with pytest.raises(ValueError):
        policy._assemble(spec.TASK,"V" if p!="V" else "D",0,ablation=m)
