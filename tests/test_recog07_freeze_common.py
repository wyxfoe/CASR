"""Isolated CPU fixture tests. Never talk to the real campaign or the simulator."""
from pathlib import Path
import socket
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_common as common
import recog07_freeze_dispatch as d
from bench_visual64_model import temporal_pool as reference_pool


@pytest.mark.parametrize("w", common.WINDOWS)
def test_sensor_contract(w):
    offsets = np.arange(-6 if w == "R4" else -30, 1, 2)
    hist = []
    for t in range(54):
        hist.append((np.arange(9, dtype=np.float32) + t,
                     np.broadcast_to(np.uint8(t), (2, 256, 256, 3)),
                     np.broadcast_to(np.array([t, 80+t], dtype="u1")[:, None, None], (2, 28, 16))))
        if t in (0, 4, 30, 31, 52):
            p = common.pack_history(hist[-32:], w)
            np.testing.assert_array_equal(p["state"], hist[-1][0])
            np.testing.assert_array_equal(p["rgb"][:, 0, 0, 0, 0], np.maximum(t + offsets, 0))
            np.testing.assert_array_equal(p["touch"][:, 0, 0, 0], common.history(t))
            np.testing.assert_array_equal(p["touch"][:, 1, 0, 0], 80+common.history(t))
    ix = np.arange(101, dtype=np.uint32)
    np.testing.assert_array_equal(common.frames(ix, w), np.maximum(ix[:, None]+offsets, 0))
    with pytest.raises(ValueError):
        common.frames(-1, w)
    with pytest.raises(ValueError):
        common.pack_history([], w)
    n = len(offsets)
    s = torch.randn((3, n*16, 1024), generator=torch.Generator().manual_seed(1)).half()
    got = common.temporal_pool(s, w)
    assert torch.equal(got, torch.cat([reference_pool(v[None], n) for v in s]))
    if w == "R4":
        assert got is s
    with pytest.raises(ValueError):
        common.temporal_pool(s, "R4" if w == "L16" else "L16")


def test_s3_rejects_legacy_and_fixed_floor():
    q, y = np.ones((3, 9), "f"), np.ones((3, 16, 8), "f")
    q[0, 7] += np.float32(1e-6)
    n = {k: torch.from_numpy(v) for k, v in common.statistics(q, y).items()}
    assert n["cs"].eq(1e-5).all()
    z = common.normalize(torch.from_numpy(q), n)
    assert z.shape == (3, 9) and z[0, 7] != 0
    assert torch.equal(common.denormalize(torch.zeros_like(torch.from_numpy(y)), n), torch.from_numpy(y))
    with pytest.raises(ValueError):
        common.condition(np.ones((3, 36), "f"))
    with pytest.raises(ValueError):
        common.normalize(torch.zeros((2, 36)), n)


def test_budget():
    for s, n in ((False, 6), (True, 30)):
        a = d.expected(s)
        assert len(a) == n
        for rows in [a + a[:1], a[:-1], a[:-1]+a[:1]]:
            with pytest.raises(ValueError):
                d.plans(rows, s)
    for k in [("R4", "hybrid"), ("R4", "query", 9005), ("L16", "query", 9001, 1),
              ("R4", "vision", 9000.0), ("L4", "parallel")]:
        with pytest.raises(ValueError):
            d.key(*k)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    run = tmp_path/d.PROJECT
    c = run/"control"
    for n in d.FIXED:
        d.atomic(c/n, {} if not n.endswith(".csv") else d.plans(d.expected(n[0]=="r"), n[0]=="r"))
    d.atomic(c/"preflight.json", dict(passed=True, fixed=d.verify_fixed(c), git=d.BASE))
    monkeypatch.setenv("CASR_GIT_REVISION", d.BASE)
    monkeypatch.setenv("CASR_GPU_UUID", "GPU-fixture")
    opts = dict(revision=d.BASE, host=socket.gethostname(), gpu="GPU-fixture", root=str(run))
    return run, c, opts


def issue(fake, monkeypatch, scene=None):
    run, c, opts = fake
    gfile = d.claim(run, "R4", "query", scene=scene, **opts)
    g = d.read(gfile)
    p = c/"grants"/(g["grant_id"]+".json")
    d.atomic(p, gfile.read_bytes())
    monkeypatch.setenv("CASR_GRANT_SHA256", d.sha(p))
    return p, g


def test_atomic_claim_and_once_only_start(fake, monkeypatch):
    run, c, opts = fake
    p, g = issue(fake, monkeypatch)
    with pytest.raises(ValueError):
        d.claim(run, "R4", "query", **opts)
    with pytest.raises(ValueError):
        d.authorize(p, run, "L16", "query")
    with pytest.raises(ValueError):
        d.authorize(p, run, "R4", "parallel")
    with monkeypatch.context() as mp:
        mp.setattr(d.time, "time", lambda: g["expires"]+1)
        with pytest.raises(ValueError, match="expired"):
            d.authorize(p, run, "R4", "query")

    def attempt(_):
        try:
            return d.consume(p, run, "R4", "query") == g
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(8))) == 1
    assert d.read(c/"starts/R4-query-s0.json")["grant_id"] == g["grant_id"]
    d.atomic(c/"closed.json", {"sealed": True})
    with pytest.raises(ValueError):
        d.claim(run, "L16", "query", **opts)


def test_policy_and_first_archive_gates(fake, monkeypatch):
    run, c, opts = fake
    for folder in ["receipts", "deployment"]:
        d.atomic(c/folder/"R4-query-s0.json", dict(window="R4", mode="query", git=d.BASE, scene_seed=None, passed=True,
                 receipt="train/R4/query/s0/completed.json", policy_sha256="f"*64))
    p, g = issue(fake, monkeypatch, 9000)
    with pytest.raises(ValueError):
        d.authorize(p, run, "R4", "query", scene=9000, policy_sha256="0"*64)
    with pytest.raises(ValueError):
        d.authorize(p, run, "R4", "query", scene=9001, policy_sha256="f"*64)
    d.consume(p, run, "R4", "query", scene=9000, policy_sha256="f"*64)
    with pytest.raises(ValueError, match="outstanding"):
        d.claim(run, "R4", "query", scene=9001, **opts)
    folder = d.result_dir(run, "R4", "query", 9000)
    result = folder/"completed.json"
    r = dict(**g, consumed=True, sha256={})
    for bad in [dict(r, grant_id="0"*32), dict(r, policy_sha256="e"*64),
                dict(r, sha256={"missing": "0"*64})]:
        d.atomic(result, bad, replace=True)
        with pytest.raises(ValueError):
            d.accept(run, "R4", "query", 9000)
    d.atomic(result, r, replace=True)
    d.accept(run, "R4", "query", 9000)
    with pytest.raises(FileNotFoundError):
        d.claim(run, "R4", "query", scene=9001, **opts)
    d.atomic(c/"first_archive.json", dict(verified=True, grant_id=g["grant_id"]))
    d.claim(run, "R4", "query", scene=9001, **opts)
