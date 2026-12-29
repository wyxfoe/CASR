"""No physics, rendering or networks. Verify the complete U1 request/reply boundary."""
from collections import deque
import os
from pathlib import Path

import numpy as np
import pytest

from four_policy.sim import contract as c, peer, runner, uni
from uni_eval_protocol import binary
from univtac_vt_protocol import indices, lookup, sha_array


def test_isolated_worker(monkeypatch, tmp_path):
    for k in ("PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONHOME", "ISAAC_PATH", "PATH"):
        monkeypatch.setenv(k, "/kit")
    monkeypatch.delenv("CASR_WORKER_LD_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "controller-test")
    py = tmp_path / "env/bin/python"
    env = peer.environment(py, "/project/lerobot-src")
    assert not {"LD_PRELOAD", "LD_LIBRARY_PATH", "ISAAC_PATH", "PYTHONHOME"}.intersection(env)
    assert "/kit" not in str(env)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(c.SCRIPTS), str(c.SCRIPTS.parent), "/project/lerobot-src"]
    assert env["CUDA_VISIBLE_DEVICES"] == "controller-test"
    monkeypatch.setenv("CASR_WORKER_LD_LIBRARY_PATH", "/project/lib")
    assert peer.environment(py, "/project/extra")["LD_LIBRARY_PATH"] == "/project/lib"
    with pytest.raises(ValueError):
        peer.environment(py, "relative")


def test_worker_defaults_and_override(monkeypatch, tmp_path):
    for k in ("CASR_WORKER", "CASR_WORKER_PATH", "CASR_UNI_CACHE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CASR_RUN", str(tmp_path))
    monkeypatch.setenv("CASR_BASE", str(tmp_path))
    monkeypatch.setenv("CASR_GIT_REVISION", "a"*40)
    py = tmp_path / "runtime/pi01/env/bin/python"
    py.parent.mkdir(parents=True)
    py.symlink_to(Path("/bin/false"))
    cache = tmp_path / "cache/grasp_classify"
    cache.mkdir(parents=True)
    (cache / "manifest.json").touch()
    args = runner.arguments([c.UNI, "--queue", str(tmp_path / "queue")])
    assert args.worker == py and args.cache == cache
    assert args.worker_path == str(tmp_path / "runtime/pi01/lerobot-src")
    monkeypatch.setenv("CASR_WORKER", "/bin/true")
    monkeypatch.setenv("CASR_WORKER_PATH", "/project/extra")
    args = runner.arguments([c.RECOG, "--queue", str(tmp_path / "queue")])
    assert args.worker == Path("/bin/true") and args.worker_path == "/project/extra"


@pytest.mark.parametrize("method,offset", [("act", 0), ("diffusion", 1)])
def test_u1_first_and_replan(monkeypatch, method, offset):
    history = deque(maxlen=2)
    calls = []
    weight = "b"*64
    block = np.arange(16*8, dtype="f").reshape(16, 8)/128

    def receive(_):
        req = calls[-1]
        t = int(req["key"][-1])
        assert req["key"].tolist() == [offset, 8800, t]
        raw, images = req["raw"], req["images"]
        assert np.array_equal(raw[:, 0], indices(method, t))
        assert images.shape == (1+offset, 4, 256, 256, 3)
        for i, source in enumerate(indices(method, t)):
            np.testing.assert_array_equal(images[i, :, 0, 0, 0], np.arange(4) + source*10)
        received = np.moveaxis(images, -1, 2).astype("f") / 255
        return dict(key=req["key"], weight=binary(weight), images_sha=sha_array(images),
                    raw_sha=sha_array(raw), lut=lookup(images, received), normalized_sha=sha_array(received),
                    normalized_state=raw, features_var=np.ones(images.shape[:2]), block=block,
                    compute_ms=1., rng=c.noise_seed(c.UNI, 8800, t))

    monkeypatch.setattr(uni, "send", lambda _, **packet: calls.append(packet))
    monkeypatch.setattr(uni, "receive", receive)
    for t in range(9):
        image = np.broadcast_to((np.arange(4, dtype="u1")+t*10)[:, None, None, None], (4, 256, 256, 3))
        item = np.full(8, t, "f"), image
        if t == 0:
            history.append(item)
        history.append(item)
        if t in (0, 8):
            full, prefix, record = uni.plan(None, history, f"8800_{method}_tactile", t, weight)
            assert full.shape == (16, 8) and prefix.shape == (8, 8)
            np.testing.assert_array_equal(full[:, :7], block[:, :7])
            np.testing.assert_array_equal(full[:, 7], block[:, 7]*np.float32(.04))
            np.testing.assert_array_equal(prefix, full[offset:offset+8])
            assert record["normalized_touch"].shape == (1+offset, 2, 3, 256, 256)
            assert record["rng"] == [3368463095, 2066172333][t//8]
    assert len(calls) == 2


@pytest.mark.parametrize("n,success,early,reason", [
    (9, False, True, "early_stop"), (300, False, True, "early_stop"),
    (300, False, False, "step_limit"), (2, True, True, "success"), (299, False, False, None),
])
def test_u1_terminal_priority_and_audit(n, success, early, reason):
    from types import SimpleNamespace
    from four_policy.sim.uni_audit import check_terminal

    def stop():
        assert not success
        return early

    task = SimpleNamespace(cfg=SimpleNamespace(step_lim=300), eval_success=success, check_early_stop=stop)
    row = uni.terminal_row(task, {}, n)
    if reason is None:
        assert row is None
        return
    assert row == dict(steps=n, success=success, reason=reason, official_valid=True)
    ok = np.zeros(n+1, dtype=bool)
    ok[-1] = success
    check_terminal(row, ok)
    with pytest.raises(ValueError):
        check_terminal(dict(row, reason="step_limit" if n < 300 else "success"), ok)
    with pytest.raises(ValueError):
        check_terminal(row, ok[:-1])
