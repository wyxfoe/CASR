"""Synthetic packets over local sockets only. No CUDA, simulator, sampler, or deployment."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_worker_link as link
import recog07_freeze_rollout_io as io

d = link.dispatch
b = link.bridge
SIM = "GPU-00000000-0000-0000-0000-000000000001"
MODEL = "GPU-00000000-0000-0000-0000-000000000002"


@pytest.fixture
def case(tmp_path, monkeypatch):
    run = tmp_path / "server" / link.PROJECT
    sim = tmp_path / "client" / link.PROJECT
    c = run / "control"
    for i, name in enumerate(d.FIXED):
        (d.atomic(c / name, d.plans(d.expected(i == 3), i == 3))
         if name.endswith(".csv") else d.atomic(c / name, {}))
    issued = int(time.time()) - 10
    grant = dict(project=link.PROJECT, task="recog/07", git=link.REVISION, grant_id="a"*32,
                 root=str(sim), host="sim.fixture", gpu=SIM, window="R4", mode="query", train_seed=0,
                 scene_seed=9004, policy_sha256="4"*64, issued=issued, expires=issued + 7200,
                 fixed=d.verify_fixed(c), preflight_sha256="5"*64)
    path = c / "grants" / (grant["grant_id"] + ".json")
    d.atomic(path, grant)
    for name, value in dict(CASR_LINK_SHA256="f"*64, CASR_DEPLOY_SHA256="d"*64, CASR_LINK_GPU=MODEL,
                            CASR_GRANT_SHA256=d.sha(path), CASR_LINK_SOCKET=str(tmp_path / "socket")).items():
        monkeypatch.setenv(name, value)
    ready = dict(**link.binding(grant), device="NVIDIA H200", package_sha256="8"*64, pid=321,
                 host="model.fixture", verified=io.now())
    return NS(run=run, sim=sim, grant=grant, path=path, ready=ready)


def evidence(c):
    # Reproduce dispatch's serialization without invoking authorize, claim, consume or any scene code.
    g = c.grant
    marker = b.start_path(c.sim, g)
    pid = os.getpid()
    d.atomic(marker, dict(**g, grant_sha256=d.sha(c.path), started=d.now(), pid=pid))
    folder = d.result_dir(c.sim, "R4", "query", 9004)
    d.atomic(folder / "reset_entered.json",
             dict(**link.identity(g), worker=c.ready, consumed=True, start_sha256=d.sha(marker), pid=pid,
                  grant_sha256=d.sha(c.path), start=str(marker.relative_to(c.sim)), host=g["host"], gpu=SIM))
    return marker


def test_same_grant_reservation_and_fixed_contract(case):
    assert link.remote_grant(case.run, case.path) == case.grant
    folder = link.reserve(case.run, case.grant)
    assert folder == case.run / "rollout/link" / case.grant["grant_id"]
    with pytest.raises(FileExistsError):
        link.reserve(case.run, case.grant)
    (case.run / "control/protocol.json").write_bytes(b"changed")
    with pytest.raises(ValueError):
        link.remote_grant(case.run, case.path)


@pytest.mark.parametrize("change", [dict(window="L16"), dict(mode="parallel"), dict(git="0"*40),
                                    dict(gpu=MODEL), dict(scene_seed=9005), dict(train_seed=1),
                                    dict(expires=1), dict(policy_sha256="bad")])
def test_scope_rejected_even_with_matching_digest(case, change, monkeypatch):
    case.path.write_bytes(io.encoded(dict(case.grant, **change)))
    monkeypatch.setenv("CASR_GRANT_SHA256", d.sha(case.path))
    with pytest.raises(ValueError):
        link.remote_grant(case.run, case.path)


def test_digest_or_marker_mismatch(case, monkeypatch):
    marker = evidence(case)
    packet = link.proof(case.sim, case.grant, case.ready)
    assert link.verify_proof(packet, case.grant, case.ready, os.getpid()) == marker.read_bytes()
    with pytest.raises(ValueError):
        link.verify_proof(packet, case.grant, case.ready, os.getpid() + 1)
    with pytest.raises(ValueError):
        link.verify_proof(packet, case.grant, dict(case.ready, pid=322), os.getpid())
    marker.write_bytes(marker.read_bytes() + b" ")
    with pytest.raises(ValueError):
        link.proof(case.sim, case.grant, case.ready)
    monkeypatch.setenv("CASR_GRANT_SHA256", "0"*64)
    with pytest.raises(ValueError):
        link.remote_grant(case.run, case.path)


class NumericPeer:
    last_stats = [[dict(side="left"), dict(side="right")]]
    noise_sha256 = "1"*64

    def __init__(self):
        self.calls = []

    def predict(self, seed, t, *, state, rgb, touch):
        assert seed == 9004 and state.shape == (9,) and rgb.shape[0] == 4 and touch.shape[0] == 32
        self.calls.append(t)
        return np.full((16, 8), t, dtype="f")


def test_socketpair_original_runner_respond_and_receipt(case, monkeypatch):
    marker = evidence(case)
    folder = link.reserve(case.run, case.grant)
    link.save(folder / "ready.json", case.ready)
    left, right = socket.socketpair()
    for s in (left, right):
        link.peer(s)
        s.settimeout(5)
    client = NS(run=case.sim)
    monkeypatch.setattr(b, "authorize", lambda a: case.grant)
    monkeypatch.setattr(link, "socket", NS(socket=lambda *a: left, AF_UNIX=socket.AF_UNIX,
                                           SOCK_STREAM=socket.SOCK_STREAM))
    monkeypatch.setattr(link, "endpoint", lambda server: "fixture")
    monkeypatch.setattr(link, "connect", lambda s, path: None)
    model = NumericPeer()
    records, checks = [], []

    def server():
        with right:
            rows = link.exchange(right, case.grant, case.ready, model, folder, records, lambda: checks.append(1))
            result = link.complete(folder, case.ready, records, rows)
            link.send(right, completed=b.wire(result))

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(server)
        with link.service(client, case.grant) as runner:
            assert type(runner) is b.Runner and not model.calls
            runner.consumed = True
            runner.reset()
            for i in range(5):
                obs = io.observation(np.full(9, i, dtype="f"),
                                     {k: np.full((8, 8, 3), i, dtype="u1") for k in io.SENSORS})
                action = runner.select_action(obs).numpy()
                runner.requests[-1]["executed"] += 1
                np.testing.assert_array_equal(action, np.full((1, 8), 4*(i//4), dtype="f"))
        task.result()
    assert checks == [1, 1] and model.calls == [0, 4]
    receipt = d.read(folder / "completed.json")
    assert receipt["passed"] and receipt["requests"] == 2 and receipt["gpu"] == MODEL
    assert receipt["sha256"]["start.json"] == d.sha(marker)
    assert (folder / "requests.json").read_bytes() == io.encoded(runner.requests)
    assert all(not p.stat().st_mode & 0o222 for p in folder.iterdir())
    runner.requests[0]["noise_sha256"] = "0"*64
    with pytest.raises(ValueError):
        link.final_rows(runner.requests, records)


@pytest.mark.parametrize("early", [True, False])
def test_first_request_requires_proof_and_disconnect_is_terminal(case, early):
    model = NumericPeer()
    folder = link.reserve(case.run, case.grant)
    records = []
    left, right = socket.socketpair()
    with left, right:
        left.settimeout(2)
        right.settimeout(2)
        link.send(left, hello=b.wire(dict(**link.binding(case.grant), pid=os.getpid())))
        if early:
            link.send(left, key=b.wire(dict(**link.identity(case.grant), t=0)))
        left.shutdown(socket.SHUT_WR)
        with pytest.raises(ValueError if early else EOFError) as error:
            link.exchange(right, case.grant, case.ready, model, folder, records, lambda: None)
        link.complete(folder, case.ready, records, error=error.value)
    assert not model.calls and not (folder / "completed.json").exists()
    assert d.read(folder / "failed.json")["passed"] is False
    with pytest.raises(FileExistsError):
        link.reserve(case.run, case.grant)


def test_sim_wrapper_only_replaces_connection_factory(case, monkeypatch):
    import recog07_freeze_rollout as rollout

    saved = rollout.service
    calls = []
    monkeypatch.setattr(link, "check_release", lambda run, server: calls.append((run, server)))
    monkeypatch.setattr(link, "endpoint", lambda server: None)
    monkeypatch.setattr(b, "authorize", lambda a: case.grant)
    argv = ["link", "sim", "--run", str(case.sim), "--window", "R4", "--mode", "query",
            "--scene", "9004", "--grant", str(case.path)]
    monkeypatch.setattr(sys, "argv", argv.copy())

    def entry():
        assert sys.argv == argv[:1] + argv[2:] and rollout.service is link.service
        calls.append("original")

    monkeypatch.setattr(rollout, "main", entry)
    link.main()
    assert calls == [(case.sim, False), "original"] and rollout.service is saved


@pytest.mark.parametrize("bad", [dict(gpu=SIM), dict(deploy_sha256="2"*64), dict(device="NVIDIA L20")])
def test_wrong_ready_never_creates_runner(case, monkeypatch, bad):
    left, right = socket.socketpair()
    monkeypatch.setattr(b, "authorize", lambda a: case.grant)
    monkeypatch.setattr(link, "socket", NS(socket=lambda *a: left, AF_UNIX=socket.AF_UNIX,
                                           SOCK_STREAM=socket.SOCK_STREAM))
    monkeypatch.setattr(link, "endpoint", lambda server: "fixture")
    monkeypatch.setattr(link, "connect", lambda s, path: None)
    with right:
        left.settimeout(2)
        link.send(right, ready=b.wire(dict(case.ready, **bad)))
        with pytest.raises(ValueError, match="wrong H200 peer"):
            with link.service(NS(run=case.sim), case.grant):
                pytest.fail("unverified peer")
    assert not b.start_path(case.sim, case.grant).exists()


def test_private_listener_and_no_stale_replacement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("test.sock")
    with link.listener(path) as srv:
        assert not path.stat().st_mode & 0o077 and srv.gettimeout() == 600
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            link.connect(client, path)
            conn, _ = srv.accept()
            with conn:
                link.peer(conn)
    assert not path.exists()
    path.write_bytes(b"occupied")
    with pytest.raises(OSError):
        with link.listener(path):
            pytest.fail("replaced existing path")
    assert path.read_bytes() == b"occupied"
