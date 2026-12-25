import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import uni_eval_worker as w
from campaign_shared import SCENES, job_spec
from uni_eval_protocol import TrialChannel, accept, identity, match, packet_name, request_id
from uni_eval_sim import check_fresh


def spec(name="a_query"):
    return job_spec("unit", name, "a"*40, "b"*64 if name.startswith("b") else None)


@pytest.mark.parametrize("schema,n", [("S1", 32), ("S2", 29), ("S3", 8)])
def test_conditions(schema, n):
    raw = torch.arange(32).float()[None]
    raw[0, [15, 23, 31]] = torch.tensor([9., 9.1, -8.])
    norm = dict(cm=torch.full((n,), 2.), cs=torch.full((n,), 2.))
    x0, x, effective = w.conditions(raw, norm, schema)
    expected = w.select_condition(raw, schema).clone()
    assert x.shape == (1, n)
    if schema == "S1":
        assert x0[0, 15] == 3.5
        expected[:, [23, 31]] = 0
        assert x[0, 23] == x[0, 31] == -1
    else:
        assert torch.equal(x0, x)
    assert torch.equal(expected, effective)
    assert torch.equal(x, (expected - 2) / 2)
    assert torch.equal(x0, w.conditions(raw, norm, schema, native=True)[1])


def test_identity_rejects_wrong_schema_hash_or_time():
    s2, s3 = spec("b_s2"), spec("b_s3")
    a = request_id(s2, 8800, 0)
    b = request_id(s3, 8800, 0)
    packet = dict(key=a["key"], state=1, touch=2, rgb=3)
    for invalid in [b, request_id(s2, 8800, 8), request_id(s2, 8801, 0),
                    request_id(spec(), 8800, 0)]:
        with pytest.raises(ValueError):
            accept(invalid, packet, s2, 8800, 0)
    with pytest.raises(ValueError):
        accept(a, dict(packet, choice="plain"), s2, 8800, 0)
    with pytest.raises(ValueError):
        match(identity(s2, "e"*64, {}), identity(s2, "d"*64, {}))
    assert packet_name(s2, 8801, 8) != packet_name(s3, 8801, 8)
    for t in (-8, 4, 300, 304):
        with pytest.raises(ValueError):
            request_id(s2, 8801, t)


def test_reject_edits_and_completed_output(tmp_path):
    check_fresh(tmp_path)
    (tmp_path / "8801_vision").mkdir()
    with pytest.raises(ValueError):
        check_fresh(tmp_path)
    (tmp_path / "completed.json").write_text(json.dumps(dict(order=w.ORDER, sha256={"policy.pt": "a"*64})))
    with pytest.raises(ValueError, match="receipt"):
        w.check_checkpoint(tmp_path, spec())


def test_preflight_left_padding_and_views():
    seq = np.arange(32)
    q, rgb, touch = (np.stack([seq, seq + k], 1) for k in (100, 200, 300))
    for t in (0, 8, 16):
        p = w.validation_packet(q, rgb, touch, "parallel", t)
        np.testing.assert_array_equal(p["state"], q[np.maximum(0, t + np.arange(-8, 1))])
        np.testing.assert_array_equal(p["touch"], touch[np.maximum(0, t + np.arange(-31, 1))])
        np.testing.assert_array_equal(p["rgb"], rgb[np.maximum(0, t + np.array([-6, -4, -2, 0]))])


def test_original_framing_with_sealed_per_episode_receipts(monkeypatch, tmp_path):
    job = spec()
    peer = identity(job, "d"*64, {})
    y = np.arange(128, dtype="f").reshape(16, 8)
    monkeypatch.setattr(w, "request", lambda *a: {"physical": y})
    meta = dict(preflight=[[0., 0.]]*3, receipts={}, episodes={})
    one, two = socket.socketpair()
    with ThreadPoolExecutor(1) as pool, one, two:
        one.settimeout(5)
        two.settimeout(5)
        worker = pool.submit(w.serve, one, job, (None,)*4, tmp_path, meta, peer)
        handshake = w.receive(two)
        assert handshake.pop("checks").shape == (3, 2)
        match(handshake, peer)
        for scene in SCENES:
            ch = TrialChannel(two, job, scene)
            for t in (0, 8):
                w.send(ch, key=np.array([2, scene, t]), state=1, rgb=2, touch=3)
                _, prefix = w.policy_block(w.receive(ch), job["mode"])
                np.testing.assert_array_equal(prefix, y[:8])
                assert (tmp_path / packet_name(job, scene, t)).is_file()
            sha = ch.finish(dict(steps=13, replans=2))
            assert sha == w.checksum(tmp_path / f"a_query_{scene}_query.json")
        w.send(two)
        ack = w.receive(two)
        assert int(ack.pop("calls")) == 10
        assert ack.pop("packet_sha").tobytes().hex() == w.checksum(tmp_path / "inputs.json")
        match(ack, peer)
        worker.result()


@pytest.mark.parametrize("name", ["a_parallel", "a_query", "a_hybrid", "b_s2", "b_s3"])
def test_real_casr_hooks_do_not_modify_velocity(name):
    from tacloop.casr import CASR
    from train_casr_crossed import bind

    class Backbone(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.cond_embed = torch.nn.Linear(width, 8)
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])

        def forward(self, x, t, global_cond):
            h = x + self.cond_embed(global_cond)[:, None]
            for block in self.transformer_blocks:
                h = block(h)
            return h * .01

    job = spec(name)
    mode, n = job["mode"], job["cond_dim"]
    model = torch.nn.ModuleDict(dict(net=Backbone(n), casr=CASR(dim=8, heads=2, fusion=mode,
                                                                zero_init_out=False))).eval()
    norm = dict(cm=torch.zeros(n), cs=torch.ones(n), ym=torch.zeros(8), ys=torch.ones(8))
    w.check_model(model, norm, job)
    with pytest.raises(ValueError):
        w.check_model(model, norm, dict(job, mode="vision" if mode != "vision" else "query"))
    x = torch.zeros(1, n)
    flow = bind(model, "block1", torch.randn(1, 16, 8), torch.randn(1, 64, 8))
    eps = torch.randn(1, 16, 8)
    original = w.integrate(flow, x, eps, norm)
    with w.Route(model, x) as route:
        observed = w.integrate(flow, x, eps, norm, track=True)
    np.testing.assert_array_equal(original["physical"], observed["physical"])
    records = route.record()
    assert records["casr_l2"].shape == (20,)
    assert bool(records["direct_l2"].any()) == (mode in ("parallel", "hybrid"))
    assert bool(records["query_delta_l2"].any()) == (mode in ("query", "hybrid"))
    assert not model["casr"]._forward_hooks
