from pathlib import Path
import numpy as np
import pytest

from campaign_shared_ledger import check_disjoint
from s3_campaign_launch import name, stage_dir, endpoints
from s3_campaign_plan import BASE, check_protocol, pin, planned
from s3_campaign_score import pose_hits, score


def test_budget_and_nonoverlap(tmp_path):
    root = tmp_path/"uni_20261225_095514"
    (root/"orchestrator").mkdir(parents=True)
    p = planned(root.name,BASE)
    assert len(p["train"]) == 2 and len(p["new_episodes"]) == 10
    keys = [x for v in p["probes"].values() for x in v]
    assert len(set(keys)) == len(keys) == 480
    assert sum(draw == 0 for mode, scene, draw in keys) == 15
    assert all(r["checkpoint_sha256"] is None for r in p["new_episodes"])
    assert [len(x) for x in p["probes"].values()] == [5, 155, 160, 160]
    with pytest.raises(ValueError):
        name("eval", "s3_vision")
    with pytest.raises(ValueError):
        name("train", "s3_hybrid")
    assert endpoints("eval","h","s") == {"model":"h","sim":"s"}
    assert len({stage_dir(root,k,t) for k,t in
               [("train","s3_query"),("eval","s3_query"),("probe","query")]}) == 3
    pin(root, "eval", BASE, "f"*64)
    with pytest.raises(ValueError):
        pin(root, "eval", "b"*40, "f"*64)
    with pytest.raises(FileNotFoundError):
        check_protocol(root)


def test_no_concurrent_isaac_or_gpu():
    a = dict(job_id="one", role="sim", gpu="X", pid=1, start="2026-12-25T10:20:00Z",
             end="2026-12-25T10:21:00Z", exit_code=0)
    b = dict(a, job_id="two", gpu="Y")
    with pytest.raises(ValueError):
        check_disjoint([a,b])
    with pytest.raises(ValueError):
        check_disjoint([a,dict(b,role="train",gpu="X")])
    check_disjoint([a,dict(b,role="train")])


def test_pad_and_rewrite_not_post_error():
    p = np.array([0.,0.,0.,1.,0.,0.,0.])
    item = np.tile(p,(17,1))
    item[:,2] = .015
    item[:16,0] = .020
    assert pose_hits(item,p).tolist() == [False]*16+[True]
    y = np.zeros((2,16,8))
    y[0,8,6] = -.018
    y[1,0,6] = .002
    u = y[:,:8].reshape(16,8)
    q = np.zeros((17,9))
    q[1:,:8] = u
    z = dict(predicted=y, target=u, q=q, item=item, orange=np.tile(p,(17,1)),
             green=np.tile(p+[0,.16,0,0,0,0,0],(17,1)), success=np.arange(17)==16,
             physical=30+np.arange(17)*2, time=np.arange(17)/60.)
    r,_ = score(z,"orange")
    assert r["strict_all"] and r["rewrite8"] == pytest.approx(20)
    assert r["block2_mae"] == 0 and r["jump8"] == 2
    z["predicted"][0,8,6] = -.019
    r,_ = score(z,"orange")
    assert not r["strict_second"] and r["success"] and not r["joint"]


def test_probe_remote_address_is_the_training_host(monkeypatch):
    import s3_campaign_launch as master
    monkeypatch.setattr(master.legacy, "BASES", {"model": "/test-h200", "sim": "/test-l20"})
    master.register_offline_host()
    w = dict(run="uni_20261225_095514", job="probe_vision0", attempt="01")
    assert master.legacy.job_remote("probe", w) == "/test-h200/uni_20261225_095514/jobs/probe_vision0/01"
    assert master.endpoints("probe", "p", "l") == {"probe": "p"}
