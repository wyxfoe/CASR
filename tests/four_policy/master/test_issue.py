"""Exercise interrupted claims without an Isaac instance or model."""
import json
import os
import socket
import threading

import pytest
from scripts.four_policy.master.bridge import relay
from scripts.four_policy.master.fit import publish
from scripts.four_policy.master.issue import authorize, acknowledge
from scripts.four_policy.master.plan import U, T, rollout, sha

DIGEST = "e"*64
REV = "f"*40


def setup(root, task):
    q = root/"control/queues/q"
    for path in (q, root/"control/permits", root/"control/finals"):
        path.mkdir(parents=True)
    j = rollout((task, "DP-VT", 1, 8800 if task == U else 9114))
    b = dict(train=j["train"], plan_sha256=DIGEST, task=task, seed=1, method="diffusion", steps=8000,
             verified=True, checkpoint_sha256="1"*64, manifest_sha256="2"*64, completed_sha256="3"*64)
    return q, j, b


def test_abort_before_renderer_retains_claim(tmp_path):
    q, j, b = setup(tmp_path, U)
    for bad in [dict(b, seed=0), dict(b, verified=False), dict(b, steps=7999)]:
        with pytest.raises(ValueError):
            authorize(tmp_path, q, j, REV, DIGEST, bad)
    a = authorize(tmp_path, q, j, REV, DIGEST, b)
    assert os.path.samefile(a, q/"ready.json")
    (q/"ready.json").unlink()
    with pytest.raises(ValueError, match="claim"):
        authorize(tmp_path, q, j, REV, DIGEST, b)


@pytest.mark.parametrize("task", [T, U])
@pytest.mark.parametrize("success", [True, False])
def test_opaque_result_and_ack_recovery(tmp_path, task, success):
    q, j, b = setup(tmp_path, task)
    a = authorize(tmp_path, q, j, REV, DIGEST, b)
    (q/"ready.json").unlink()
    folder = tmp_path/j["out"]
    folder.mkdir(parents=True)
    n = 8 if success else 300 if task == U else 552
    outcome = dict(success=success, steps=n)
    if task == U:
        native = folder/"result.json"
        publish(native, dict(outcome, scene=j["scene"], train_seed=1))
    else:
        native = folder/"results.json"
        publish(native, dict(episodes=[dict(outcome, seed=j["scene"], status="completed",
                                            perturbation={"enabled": False})]))
    (folder/"trajectory.npz").write_bytes(b"record")
    row = dict(outcome, revision=REV, train_seed=1, seed=1, scene=j["scene"], task=task,
               method=j["method"], group=j["queue"], job_sha256=sha(a), checkpoint_sha256=b["checkpoint_sha256"],
               completed_sha256=b["completed_sha256"], manifest_sha256=b["manifest_sha256"], frames=n+1,
               consumed=True, official_valid=True, archive_complete=True, gaps=[],
               sha256={native.name: sha(native), "trajectory.npz": sha(folder/"trajectory.npz")})
    publish(folder/"completed.json", row)
    done = q/"done.json"
    publish(done, dict(row, ok=True, out=str(folder)))
    # Failure after committing the final hardlink but before removing the transport copy.
    final = tmp_path/"control/finals"/(j["key"]+".json")
    os.link(done, final)
    assert acknowledge(tmp_path, q, j, DIGEST)["success"] is success
    assert not done.exists() and json.loads(final.read_text())["success"] is success
    with pytest.raises(ValueError):
        authorize(tmp_path, q, j, REV, DIGEST, b)


def test_relay_is_one_session_and_preserves_binary():
    a, b = socket.socketpair()
    c, d = socket.socketpair()
    with a, b, c, d:
        for s in (a, d):
            s.settimeout(3)
        worker = threading.Thread(target=relay, args=(b, c.fileno(), c.fileno()), daemon=True)
        worker.start()
        for sender, rx in ((a, d), (d, a)):
            payload = bytes(range(256))*40
            sender.sendall(payload)
            got = b""
            while len(got) < len(payload):
                got += rx.recv(2048)
            assert got == payload
        a.shutdown(socket.SHUT_RDWR)
        worker.join(3)
        assert not worker.is_alive()
