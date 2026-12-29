"""CPU tests for dispatch guards. No real host metadata, GPU commands, runtime or policy calls."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from scripts.fig6.replay import capture, journal, lease, recover

DEVICE = "GPU-" + "-".join(["a" * n for n in (8, 4, 4, 4, 12)])


@pytest.fixture
def grant(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(lease.socket, "gethostname", lambda: "training")
    monkeypatch.setattr(lease.time, "time", lambda: 100)
    return dict(hostname="training", device="NVIDIA H200", uuid=DEVICE, exclusive=True, purpose="fig6",
                allocation_id="unit", ledger_sha256="ledger", expires_epoch=200, jobs=["self", "cross"])


def test_invalid_grants_fail_before_any_device_access(grant, tmp_path, monkeypatch):
    monkeypatch.setattr(lease, "assert_host", lambda _: pytest.fail("no device access"))
    for field, value in dict(hostname="other", device="NVIDIA L20", uuid="0", exclusive=False, purpose="other",
                             expires_epoch=100, allocation_id="", ledger_sha256="stale").items():
        with pytest.raises(ValueError), lease.reserve(tmp_path, dict(grant, **{field: value}), "ledger"):
            pytest.fail("invalid lease granted")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", DEVICE)
    with pytest.raises(ValueError, match="hide CUDA"), lease.reserve(tmp_path, grant, "ledger"):
        pytest.fail("unsafe initial environment")


def test_only_one_h200_from_homogeneous_node(tmp_path):
    directory = tmp_path / "information"
    directory.mkdir()
    path = directory / "information"
    path.write_text(f"Model: NVIDIA H200\nGPU UUID: {DEVICE}\n")
    lease.assert_host(DEVICE, tmp_path)
    with pytest.raises(ValueError, match="absent"):
        lease.assert_host(DEVICE.replace("a", "b"), tmp_path)
    second = tmp_path / "mixed"
    second.mkdir()
    (second / "information").write_text(f"Model: NVIDIA L20\nGPU UUID: {DEVICE}\n")
    with pytest.raises(ValueError, match="only H200 nodes"):
        lease.assert_host(DEVICE, tmp_path)


def test_nonblocking_global_lock_and_busy_rejection(grant, tmp_path, monkeypatch):
    (tmp_path / "campaign_locks").mkdir()
    monkeypatch.setattr(lease, "assert_host", lambda _: None)
    used, apps = 42, ""

    def fake_query(argv, **kwargs):
        assert argv[:3] == ["nvidia-smi", "-i", DEVICE]
        return apps if argv[3] == "--query-compute-apps=pid" else f"{DEVICE}, NVIDIA H200, {used}"

    monkeypatch.setattr(lease.subprocess, "check_output", fake_query)
    with lease.reserve(tmp_path, grant, "ledger") as (_, seen):
        assert seen == used
        with pytest.raises(BlockingIOError), lease.reserve(tmp_path, grant, "ledger"):
            pytest.fail("double assignment")
    for used, apps in ((1000, ""), (0, "1234")):
        with pytest.raises(ValueError, match="busy"), lease.reserve(tmp_path, grant, "ledger"):
            pytest.fail("busy device")
    assert lease.lock_path(tmp_path, grant).is_file()


def test_explicit_named_retry_only(tmp_path):
    job = dict(job_id="fixture")
    assert journal.permit(tmp_path, job, "packet") == 1
    with pytest.raises(ValueError):
        journal.permit(tmp_path, job, "packet", "wrong key")
    folder = tmp_path / "jobs/fixture/0001"
    folder.mkdir(parents=True)
    journal.put(folder / "start.json", dict(job=job, packet_sha256="packet"))
    with pytest.raises(ValueError):
        journal.permit(tmp_path, job, "packet")
    with pytest.raises(ValueError):
        journal.permit(tmp_path, job, "different", "repaired")
    assert journal.permit(tmp_path, job, "packet", "repaired") == 2
    (folder / "raw.npz").write_bytes(b"pending inspection")
    with pytest.raises(ValueError):
        journal.permit(tmp_path, job, "packet", "repaired")
    journal.put(folder / "result.json", dict(status="failed_validation", start_sha256=journal.sha(folder / "start.json")))
    with pytest.raises(ValueError, match="quarantined"):
        journal.permit(tmp_path, job, "packet", "repaired")


def test_allowlist_and_source_first(tmp_path, grant, monkeypatch):
    args = SimpleNamespace(journal=tmp_path, root=tmp_path, run=tmp_path / "run")
    source = dict(job_id="self", role="self", archive_key="fixture", request_t=52, source_mode="NF", train_seed=1)
    other = dict(source, job_id="cross", role="cross")
    monkeypatch.setattr(recover, "source_id", lambda job: "self")
    jobs = {"self": source, "cross": other}
    row = dict(packet_sha256="packet", input_ready=True, status="awaiting_h200")
    entries = [dict(row, job_id="self"), dict(row, job_id="cross")]
    assert [r["job_id"] for r in recover.choose(args, entries, jobs, grant)["selected"]] == ["self", "cross"]
    for ids in ([], ["self", "self"], ["cross"], ["new"]):
        with pytest.raises(ValueError):
            recover.choose(args, entries, jobs, dict(grant, jobs=ids))
    entries[0]["status"] = "complete"
    with pytest.raises(ValueError, match="already complete"):
        recover.choose(args, entries, jobs, grant)
    monkeypatch.setattr(recover, "checked_output", lambda *a: {"origin": "cache"})
    monkeypatch.setattr(recover, "probe6_card", lambda _: "wrong card")
    with pytest.raises(ValueError, match="source H200"):
        recover.choose(args, entries, jobs, dict(grant, jobs=["cross"]))


@pytest.mark.parametrize("mode", ["V", "NF"])
def test_observer_hooks_are_read_only_and_removed(mode):
    callbacks = []

    class Registration:
        def register_forward_hook(self, callback):
            callbacks.append(callback)
            return SimpleNamespace(remove=lambda: callbacks.remove(callback))

        register_forward_pre_hook = register_forward_hook

    reader = Registration()
    reader.mode, reader.correction = mode, mode == "NF"
    reader.training = reader.direct = reader.shared = False
    reader.observer, reader.norm_q = None, Registration()
    for name in ("attn_cur", "attn_hist", "attn_q"):
        setattr(reader, name, SimpleNamespace(q=Registration(), k=Registration(), v=Registration()))
    hooks = capture.Hooks(mode)
    with pytest.raises(RuntimeError), ExitStack() as cleanup:
        hooks.install(dict(casr=reader, net=Registration()), cleanup)
        assert len(callbacks) == (12 if mode == "NF" else 9)
        reader.observer = {k: object() for k in ("c", "r", "valid", "x", "y", "gh", "u", "gq")}
        before = reader.observer.copy()
        assert callbacks[0](None, (1, 2)) is None and callbacks[1](None, (3,)) is None
        for callback in callbacks[2:]:
            assert callback(reader, (), 42) is None
        assert reader.observer == before and hooks.rows["history_out"][0] is before["r"]
        assert ("touch_q" in hooks.rows) == (mode == "NF")
        raise RuntimeError("force unwinding")
    assert callbacks == []
