"""Use a numeric stub and a local socketpair only. No model, policy job, or GPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_rollout_io as io
import recog07_freeze_worker as worker
import recog07_freeze_worker_service as bridge


def grant(window="L16"):
    return dict(task=worker.TASK, project=worker.PROJECT, window=window, mode="query", scene_seed=9002,
                train_seed=0, grant_id="5"*32, git="7"*40, policy_sha256="a"*64)


class Stub:
    noise_sha256 = "8"*64
    last_stats = [[{}, {}]]

    def __init__(self, window):
        self.window = window

    def predict(self, seed, t, *, state, rgb, touch):
        assert seed == 9002
        worker.validate_packet(self.window, state, rgb, touch)
        np.testing.assert_array_equal(state, np.full(9, t))
        for k in (0, 1):
            np.testing.assert_array_equal(rgb[:, k, 0, 0, 0], bridge.frames(t, self.window) + 50*k)
            np.testing.assert_array_equal(touch[:, k, 0, 0], bridge.history(t) + 50*(k+2))
        return np.repeat((np.arange(16, dtype="f") + t)[:, None], 8, axis=1)


@pytest.mark.parametrize("window", bridge.WINDOWS)
def test_real_socket_bytes_and_continuous_history(window):
    g = grant(window)
    client, peer = socket.socketpair()
    client.settimeout(10)
    peer.settimeout(10)

    def replies():
        for t in range(0, 37, 4):
            bridge.send(peer, **bridge.respond(Stub(window), g, t, bridge.receive(peer)))
        assert bridge.receive(peer) == {}

    r = bridge.Runner(client, g, {})
    with pytest.raises(ValueError):
        r.reset()
    r.consumed = True
    r.reset()
    with pytest.raises(ValueError):
        r.reset()
    with ThreadPoolExecutor(max_workers=1) as thread, client, peer:
        task = thread.submit(replies)
        for t in range(37):
            obs = io.observation(np.full(9, t, dtype="f"),
                                 {k: np.full((8, 8, 3), t + 50*i, dtype="u1")
                                  for i, k in enumerate(io.SENSORS)})
            y = r.select_action(obs).numpy()
            np.testing.assert_array_equal(y, np.full((1, 8), t))
        bridge.send(client)
        task.result()
    assert len(r.chunks) == 10 and len(r.pending) == 3 and len(r.rows) == 32
    assert [i["t"] for i in r.requests] == list(range(0, 37, 4))
    assert r.requests[-1]["touch_indices"] == list(range(5, 37))
    assert r.requests[1]["rgb_indices"] == bridge.frames(4, window).tolist()
    r.finished = True
    with pytest.raises(ValueError):
        r.select_action(obs)


@pytest.mark.parametrize("change", [dict(window="R4"), dict(t=4), dict(scene_seed=9003),
                                    dict(policy_sha256="b"*64), dict(mode="vision"), dict(grant_id="e"*32)])
def test_foreign_key_cannot_reach_worker(change):
    key = dict(**grant(), t=0)
    key.update(change)
    packet = dict(state=None, rgb=None, touch=None, key=bridge.wire(key))
    with pytest.raises(ValueError, match="wrong request"):
        bridge.respond(None, grant(), 0, packet)


def test_privileged_fields_and_limit_rejected():
    p = dict(state=None, rgb=None, touch=None, key=bridge.wire(dict(**grant(), t=0)))
    for step, packet in ((0, dict(p, objects=[])), (552, p)):
        with pytest.raises(ValueError, match="wrong request"):
            bridge.respond(None, grant(), step, packet)


def test_worker_environment_does_not_use_kit(monkeypatch, tmp_path):
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "HDF5_PLUGIN_PATH"):
        monkeypatch.setenv(key, "/kit")
    monkeypatch.setenv("CASR_GRANT_SHA256", "f"*64)
    env = bridge.worker_env(tmp_path)
    assert "/kit" not in str(env) and env["CASR_GRANT_SHA256"] == "f"*64
    assert str(tmp_path / "worker") in env["HDF5_PLUGIN_PATH"]


def test_deployment_receipt_links_policy_source_and_thresholds(tmp_path):
    g = grant()
    folder = bridge.dispatch.result_dir(tmp_path, g["window"], g["mode"])
    folder.mkdir(parents=True)
    for name in ("completed.json", "val.npz"):
        (folder / name).write_bytes(b"stub")
    check = worker.check_path(tmp_path, g["window"], g["mode"], g["policy_sha256"])
    check.mkdir(parents=True)
    sensor, source = {"ae": "e"*64}, {"source": "b"*64}
    entries = [dict(t=t, exact=True, validation=dict(passed=True, arm_rad=.005, gripper=.05),
                    visual=dict(rel_l2=.05), touch=dict(rel_l2=.005)) for t in io.TICKS]
    payload = dict(**g, sensor=sensor, source_sha256=source, passed=True, ticks=io.TICKS, rows=entries,
                   train_receipt_sha256=bridge.checksum(folder / "completed.json"),
                   validation_sha256=bridge.checksum(folder / "val.npz"), episode=io.VAL, resets=0)
    path = check / "completed.json"
    io.publish(path, payload)
    assert bridge.deployment(tmp_path, g, sensor, source) == bridge.checksum(path)
    with pytest.raises(ValueError):
        bridge.deployment(tmp_path, g, sensor, {})
    entries[-1]["validation"]["arm_rad"] += 1e-6
    path.write_bytes(io.encoded(payload))
    with pytest.raises(ValueError):
        bridge.deployment(tmp_path, g, sensor, source)
