"""Tests exercise neither accelerators nor the real cache."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import recog07_freeze_train_cache as cache
import recog07_freeze_train_data as data
import recog07_freeze_common as common


def test_exclusive_shards_and_claim(tmp_path):
    plan = dict(shards=8, rows=list(range(90)))
    parts = [cache.shard_rows(plan,i) for i in range(8)]
    assert list(map(len,parts)) == [12,12]+[11]*6
    assert sorted(sum(parts,[])) == list(range(90))
    with pytest.raises(ValueError):
        cache.shard_rows(plan,-1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _:cache.share_plan(tmp_path,plan),range(8)))
    with pytest.raises(ValueError):
        cache.share_plan(tmp_path,dict(plan,shards=7))
    with pytest.raises(FileExistsError):
        data.publish(tmp_path/"plan.json",plan)


def test_only_causal_frames_and_complete_labels():
    short,long,pad = cache.indices(53)
    assert not long[0].any() and list(long[4]) == [0]*14+[2,4]
    np.testing.assert_array_equal(long[52],np.arange(22,53,2))
    np.testing.assert_array_equal(short,long[:,-4:])
    np.testing.assert_array_equal(pad[52],np.arange(21,53))
    s = np.arange(18*9,dtype=np.float32).reshape(18,9)
    u = np.arange(18*8,dtype=np.float32).reshape(18,8)
    class Stub:
        demo = {"actions":u}
        def proprio(self, ix):
            return s[ix]
        def action(self, ix):
            return u[ix]
    q,y = data.labels(Stub())
    np.testing.assert_array_equal(q,s[:3])
    np.testing.assert_array_equal(y[0],u[:16])
    np.testing.assert_array_equal(y[2],u[-16:])


@pytest.mark.parametrize("episode,t",[(6,0),(5,-1),(5,242),(5,1.25),("recog/07/../6",1)])
def test_reject_before_payload_access(monkeypatch,episode,t):
    rows = [dict(name="recog/07/5",seed=5,count=242)]
    monkeypatch.setattr(data,"catalog",lambda _:({},rows))
    monkeypatch.setattr(data,"recording",lambda *_:pytest.fail("payload opened"))
    with pytest.raises(ValueError):
        data.read_observation(None,"R4",episode,t)


def test_batched_real_pixels_reach_l16_only(monkeypatch):
    calls = []
    def encode(vm,pixels,index,window):
        assert pixels.shape == (5,2,3,256,256)
        assert window == "L16" and index.shape[1] == 16
        calls.extend(pixels[index,0,0,0,0].tolist())
        return torch.ones(len(index),64,1024,dtype=torch.float16)
    monkeypatch.setattr(common,"visual_tokens",encode)
    rgb = np.broadcast_to(np.arange(5,dtype="u1")[:,None,None,None,None],(5,2,256,256,3)).copy()
    ix = cache.indices(5)[1]
    out = cache.encode_long(None,rgb,ix,2,"cpu")
    assert out.shape == (5,64,1024) and calls == ix.tolist()


def test_no_duplicate_extraction_and_digest_rejection(tmp_path,monkeypatch):
    row = dict(name="recog/07/5",seed=5,ordinal=0,count=1,native_sha256="x")
    q = np.zeros((1,9),dtype="f")
    y = np.zeros((1,16,8),dtype="f")
    v = np.ones((1,64,1024),dtype="f2")
    z = np.ones((1,16,512),dtype="f2")
    z[:,:,0] = -1
    monkeypatch.setattr(data,"recording",lambda *_:nullcontext(None))
    monkeypatch.setattr(data,"labels",lambda _:(q,y))
    monkeypatch.setattr(data,"sensors",lambda *_:np.zeros((1,2,256,256,3),dtype="u1"))
    monkeypatch.setattr(data,"native_arrays",lambda *_:(v,z))
    calls = []
    def encode(*args):
        calls.append(1)
        return -v
    monkeypatch.setattr(cache,"encode_long",encode)
    args = (None,tmp_path,dict(batch=1),row,None,None,"cpu")
    done = cache.materialize(*args)
    with pytest.raises(FileExistsError):
        cache.materialize(*args)
    assert calls == [1]
    old = cache.read_episode(tmp_path,"R4",row,done["files"])
    new = cache.read_episode(tmp_path,"L16",row,done["files"])
    np.testing.assert_array_equal(old["touch"],new["touch"])
    np.testing.assert_array_equal(-old["video"],new["video"])
    with pytest.raises(ValueError):
        cache.read_episode(tmp_path,"R4",row,dict(done["files"],R4=done["files"]["L16"]))
    with pytest.raises(ValueError):
        data.check_arrays(row,np.zeros((1,36),dtype="f"),y,v,z)
    with pytest.raises(ValueError):
        data.check_arrays(row,q,y,v,z*0)


def test_statistics_protection(tmp_path):
    norm = common.statistics(np.zeros((3,9),"f"),np.zeros((3,16,8),"f"))
    np.savez(tmp_path/"stats.npz",**norm)
    assert cache.load_stats(tmp_path)["cs"].shape == (9,)
    np.savez(tmp_path/"stats.npz",**dict(norm,cs=np.zeros(9,"f")))
    with pytest.raises(ValueError):
        cache.load_stats(tmp_path)
