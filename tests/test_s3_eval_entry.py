"""CPU-only protocol and rejection tests. No task or simulator is instantiated."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import campaign_shared
import s3_campaign_contract as contract
import s3_eval_worker as worker
from eval_univtac import policy_block
from s3_eval_protocol import attempt_id, begin_scene, deployed_job, peer_id
from s3_eval_sim import TrialChannel, check_fresh
from uni_eval_protocol import accept, match, request_id
from univtac_data import MODES, SEEDS


def job(mode="parallel", sha="c"*64):
    return contract.job_spec("uni_20261225_095514", "s3_" + mode, "a"*40, sha, "b"*40)


@pytest.mark.parametrize("mode", ["parallel", "query"])
def test_only_new_sealed_job_can_start(tmp_path, mode, monkeypatch):
    path = tmp_path / "job.json"
    spec = job(mode)
    monkeypatch.setenv("CASR_GIT_REVISION", spec["source_sha"])
    path.write_text(json.dumps(spec))
    assert deployed_job(path) == spec
    with pytest.raises(KeyError):
        campaign_shared.read_job(path)
    for bad in (contract.vision_job(), dict(spec, cond_dim=32), dict(spec, variant="physical_zero"),
                dict(spec, mode="vision"), dict(spec, source_sha="d"*40), dict(spec, train_seed=1),
                dict(spec, scenes=list(reversed(SEEDS))), dict(spec, checkpoint_sha256=contract.VISION),
                dict(spec, checkpoint_sha256=campaign_shared.HISTORY[mode]),
                contract.train_spec(spec["run_id"], spec["job_id"], spec["train_sha"])):
        path.write_text(json.dumps(bad))
        with pytest.raises((KeyError, ValueError)):
            deployed_job(path)


def test_wrong_training_receipt_or_weight_rejected_before_loading(tmp_path):
    weights = tmp_path / "policy.pt"
    weights.write_bytes(b"only receipt verification")
    spec = job(sha=worker.checksum(weights))
    receipt = {k: spec[k] for k in ("run_id", "job_id", "mode", "schema", "variant", "cond_dim", "config_sha256")}
    receipt.update(step=8000, seed=0, git_sha=spec["train_sha"], weights_sha256=spec["checkpoint_sha256"])
    path = tmp_path / "train_verified.json"
    for field, value in (("cond_dim", 32), ("job_id", "s3_query"), ("mode", "query"), ("schema", "S2"),
                         ("seed", 1), ("step", 7999), ("git_sha", spec["source_sha"]),
                         ("config_sha256", "e"*64), ("run_id", contract.OLD_RUN), ("variant", "physical_zero")):
        path.write_text(json.dumps({**receipt, field: value}))
        with pytest.raises(ValueError, match="receipt"):
            worker.load(tmp_path, tmp_path, spec, "cpu")
    path.write_text(json.dumps(receipt))
    assert contract.verify_receipt(tmp_path, spec) == receipt
    weights.write_bytes(b"wrong mode weights")
    with pytest.raises(ValueError, match="hash"):
        worker.load(tmp_path, tmp_path, spec, "cpu")


def test_attempt_scene_and_partial_output_guard(tmp_path):
    a = tmp_path / "01" / "sim"
    a.mkdir(parents=True)
    assert attempt_id(a) == "01"
    check_fresh(a)
    (a / "8800_query").mkdir()
    with pytest.raises(ValueError):
        check_fresh(a)
    for attempt in ("00", "1", "old"):
        with pytest.raises(ValueError):
            attempt_id(tmp_path / attempt / "sim")
    spec = job()
    peer = peer_id(spec, "e"*64, {}, "01")
    with pytest.raises(ValueError):
        match(peer, peer_id(spec, "e"*64, {}, "02"))
    with pytest.raises(ValueError):
        match(peer, peer_id(job("query"), "e"*64, {}, "01"))
    left, right = socket.socketpair()
    with left, right:
        worker.send(left, **peer, begin=request_id(spec, 8801, 0)["key"])
        with pytest.raises(ValueError):
            begin_scene(right, peer, spec, 8800, model=False)
    h = request_id(spec, 8800, 0)
    data = dict(key=h["key"], state=1, rgb=2, touch=3)
    for scene, t in [(8801, 0), (8800, 8), (8800, 4)]:
        with pytest.raises(ValueError):
            accept(h, data, spec, scene, t)
    with pytest.raises(ValueError):
        accept(h, dict(data, goal="orange"), spec, 8800, 0)


def path_record(mode):
    a = np.arange(32, dtype="f")[None]
    return dict(condition=a, effective=a[:, :8], x=a[:, :8], x_native=a[:, :8],
                query_delta_l2=np.full(20, float(mode == "query")),
                direct_l2=np.full(20, float(mode == "parallel")),
                casr_l2=np.ones(20), query_sum_error=np.zeros(20))


@pytest.mark.parametrize("mode", ["parallel", "query", "vision"])
def test_no_wrong_route_or_lag_intervention(mode):
    record = path_record(mode)
    worker.check_paths(record, mode)
    for field in ("query_delta_l2", "direct_l2", "casr_l2", "query_sum_error"):
        bad = record[field].copy()
        bad[19] = 1 - bad[19]
        with pytest.raises(ValueError):
            worker.check_paths({**record, field: bad}, mode)
    for field in ("x", "effective"):
        with pytest.raises(AssertionError):
            worker.check_paths({**record, field: record[field] + 1}, mode)


@pytest.mark.parametrize("mode", ["parallel", "query"])
def test_inherited_framing_and_partial_last_prefix(monkeypatch, tmp_path, mode):
    spec = job(mode)
    peer = peer_id(spec, "e"*64, {}, "01")
    meta = dict(preflight=[[0., 0.]]*3, attempt="01", receipts={}, episodes={})
    block = np.arange(128, dtype="f").reshape(16, 8)
    monkeypatch.setattr(worker, "request", lambda *args: dict(physical=block, **path_record(mode)))
    monkeypatch.setattr(worker, "check_model", lambda *args: None)
    one, two = socket.socketpair()
    with ThreadPoolExecutor(1) as pool, one, two:
        one.settimeout(5)
        two.settimeout(5)
        done = pool.submit(worker.serve, one, spec, (None,)*4, tmp_path, meta, peer)
        handshake = worker.receive(two)
        assert handshake.pop("checks").shape == (3, 2)
        match(handshake, peer)
        for scene in SEEDS:
            begin_scene(two, peer, spec, scene, model=False)
            ch = TrialChannel(two, spec, scene)
            for t in (0, 8, 16):
                worker.send(ch, key=np.array([MODES.index(mode), scene, t]), state=1, rgb=2, touch=3)
                _, prefix = policy_block(worker.receive(ch), mode)
                np.testing.assert_array_equal(prefix, block[:8])
            sha = ch.finish(dict(steps=18, replans=3))
            assert sha == worker.checksum(tmp_path / f's3_{mode}_{scene}_{mode}.json')
        worker.send(two)
        ack = worker.receive(two)
        assert int(ack.pop("calls")) == 15
        assert ack.pop("packet_sha").tobytes().hex() == worker.checksum(tmp_path / "inputs.json")
        match(ack, peer)
        done.result()
