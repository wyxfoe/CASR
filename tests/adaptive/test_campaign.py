"""CPU tests for the finite development matrix, IPC and evidence store."""
import csv
import importlib
import json
from pathlib import Path
import shutil
import socket

import numpy as np
import pytest


@pytest.fixture
def code(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return tuple(importlib.import_module("adaptive_" + s) for s in (
        "plan", "rollouts", "native_queue", "client", "preserve"))


@pytest.fixture
def run(code, tmp_path):
    plan = code[0]
    c = tmp_path / "control"
    for child in ("grants", "receipts", "persistent", "inputs"):
        (c / child).mkdir(parents=True)
    scenes = dict(scenes=[dict(scene=i, duplicate_of=None)
                          for i in (*range(9000, 9005), *range(9100, 9115))],
                  indexed_demonstrations=100, environment_resets=0,
                  nominal=True, t2_target_slots=[8, 7, 0])
    (c / "brief.md").write_text("CPU synthetic")
    plan.emit(c / "scenes.json", plan.encoded(scenes))
    plan.freeze(tmp_path)
    return tmp_path


def test_strict_counts_immutable_labels(run, code):
    plan, dispatch = code[:2]
    c = run / "control"
    with (c / "train_plan.csv").open() as f:
        tr = list(csv.DictReader(f))
    assert len(tr) == 90 and len({r["config_hash"] for r in tr}) == 90
    assert all(int(r["steps"]) == 8000 and int(r["batch"]) == 128 for r in tr)
    assert len(dispatch.jobs(run, "T")) == 600 and len(dispatch.jobs(run, "U")) == 60
    assert dispatch.jobs(run, "T")[:2] == [("Full", 0, 9000), ("D", 0, 9000)]
    assert dispatch.jobs(run, "U")[:2] == [("Full", 0, 8801), ("D", 0, 8801)]
    assert all(k[-1] >= 9100 for k in dispatch.jobs(run, "T")[150:])
    assert plan.authorize(run, plan.TM, "Full", 2, 9114)["queue"] == "T2"
    for bad in [(plan.TM, "Full", 2, 9115), (plan.UNI, "DPX", 2, 8801),
                ("draw", "Full", 3, None), ("dispense", "D", 0, 8800)]:
        with pytest.raises(ValueError, match="unassigned"):
            plan.authorize(run, *bad)
    p = c / "rollout_plan.csv"
    p.write_text(p.read_text().replace("9000", "9005"))
    with pytest.raises(ValueError, match="changed signed"):
        plan.authorize(run, plan.TM, "V", 0)
    with pytest.raises(FileExistsError):
        plan.freeze(run)


def test_slice_refuses_missing_or_repeated_assignment(run, code):
    from types import SimpleNamespace
    plan, dispatch, queue = code[:3]
    remote = SimpleNamespace(r="/case")
    c = run / "control"
    rev = "0" * 40
    (c / "inputs/deploy.sha").write_text(rev)
    for i, (mode, seed, scene) in enumerate(dispatch.jobs(run, "U")[:3]):
        done = dict(task=plan.UNI, mode=mode, seed=seed, scene=scene)
        if i < 2:
            plan.emit(c / "receipts" / f"U_{i:03d}.json", plan.encoded(done))
    release = c / f"deploy_{plan.UNI}_{mode}_s{seed}.json"
    data = dict(**done, revision=rev, checkpoint_sha256="a"*64, valid=True,
                rows=[dict(valid=True, exact_singleton=True)])
    plan.emit(release, plan.encoded(data))
    with pytest.raises(FileNotFoundError):
        dispatch.dispatch_record(run, remote.r, "U", 2, rev)
    plan.emit(c / f"expand_{plan.UNI}.json", plan.encoded(dict(
        task=plan.UNI, engineering_accepted=True, protocol_sha256=plan.sha(c / "protocol.json"))))
    persisted = c / "persistent" / release.name
    plan.emit(persisted, plan.encoded(dict(sha256=plan.sha(release))))
    assert queue.released(run, remote, "U02", 2, 3) == rev
    release.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="persistence"):
        queue.released(run, remote, "U02", 2, 3)
    data["rows"][0]["exact_singleton"] = False
    release.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not cleared"):
        queue.released(run, remote, "U02", 2, 3)
    (c / "grants/U_002_1.json").write_text("{}")
    with pytest.raises(ValueError, match="reconcile"):
        queue.released(run, remote, "U02", 2, 3)
    for idx in (-1, 60):
        with pytest.raises(ValueError, match="outside"):
            dispatch.dispatch_record(run, remote.r, "U", idx, rev)


def test_lease_identities_and_manual_retry(run, code, monkeypatch):
    plan, dispatch, queue = code[:3]
    for candidate in ("T/../U02", "V00", "U0", "U02;foo", ""):
        with pytest.raises(ValueError):
            queue.identity(candidate)
    assert queue.identity("T03") == ("tsvc03", "simT03")
    class Node:
        r = "/dummy"
        def sh(self, script):
            raise AssertionError("must not contact a host on failed authorization")
    monkeypatch.setattr(dispatch, "Node", lambda *_: Node())
    monkeypatch.setattr(dispatch, "dispatch_record", lambda *_: {})
    c = run / "control"
    (c / "infra").mkdir()
    plan.emit(c / "infra/T_000_1.json", plan.encoded(dict(no_official_outcome=False)))
    with pytest.raises(ValueError, match="unreconciled"):
        dispatch.dispatch(run, "T02", 0, 2, "0" * 40)
    (c / "receipts/T_000.json").write_text("{}")
    with pytest.raises(ValueError, match="claimed"):
        dispatch.dispatch(run, "T02", 0, 1, "0" * 40)


@pytest.mark.parametrize("mode", ["V", "Full", "NH", "D", "DPX"])
def test_wire_history_and_touch_are_lossless_and_scoped(code, mode):
    client = code[3]
    rgb = np.broadcast_to(np.arange(17, dtype=np.uint8)[:, None, None, None, None],
                          (17, 2, 256, 256, 3)).copy()
    state = np.arange(9, dtype=np.float32)
    request = dict(rgb=rgb, state=state, length=17, touch=np.arange(64, dtype=np.float32))
    meta, data, sent = client.encode_packet(request, mode, set())
    assert ("touch" in data) == (mode != "V")
    assert len(meta["frames"]) == (1 if mode == "NH" else 17)
    out, recv = client.decode_packet(meta, data, mode, {})
    assert np.array_equal(out["rgb"], rgb if mode != "NH" else np.repeat(rgb[-1:], 17, axis=0))
    assert np.array_equal(out["state"], state)
    if mode != "V":
        assert np.array_equal(out["touch"], request["touch"])
    # Same frame identifiers reuse bytes only, no hidden feature or action history.
    meta, data, _ = client.encode_packet(request, mode, sent)
    assert len(data["rgb"]) == 0
    out2, _ = client.decode_packet(meta, dict(data), mode, recv)
    assert all(np.array_equal(out[k], out2[k]) for k in out)
    with pytest.raises(ValueError, match="schema"):
        client.decode_packet(meta, dict(data, labels=state), mode, recv)
    with pytest.raises(ValueError, match="integrity"):
        client.decode_packet(meta, dict(data, state=state+1), mode, recv)


def test_ipc_eof_and_response(code):
    client = code[3]
    left, right = socket.socketpair()
    with left, right:
        a = np.arange(128, dtype=np.float32).reshape(16, 8)
        client.write(left, dict(op="plan", t=16), target=a)
        status, arrays = client.read(right)
        assert status["t"] == 16 and np.array_equal(a, arrays["target"])
        left.shutdown(socket.SHUT_WR)
        with pytest.raises(EOFError):
            client.read(right)


@pytest.mark.skipif(not shutil.which("zstd"), reason="lossless CLI required")
def test_archive_checks_every_native_member(tmp_path, code):
    plan, _, _, _, store = code
    folder = tmp_path / "sealed"
    (folder / "raw").mkdir(parents=True)
    (folder / "raw/frame.rgb").write_bytes(bytes(range(256)))
    (folder / "completed.json").write_text("{}")
    expected = {p.relative_to(folder).as_posix(): plan.sha(p)
                for p in folder.rglob("*") if p.is_file()}
    out = tmp_path / "store/demo.tar.zst"
    assert store.archive(folder, out, expected) == plan.sha(out)
    store.verify_tar(out, expected)
    with pytest.raises(ValueError, match="checksum"):
        store.verify_tar(out, {**expected, "raw/frame.rgb": "0"*64})
    with pytest.raises(ValueError, match="incomplete"):
        store.verify_tar(out, {**expected, "extra": "0"*64})
