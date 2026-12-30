"""Offline tests. No Kit, socket, GPU, trained model or real equipment."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import hashlib
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import adaptive_client as wire
from casr_direct_temporal.sim import consumer, contract, score
from casr_direct_temporal.sim.archive import verify_response
from recog07_freeze_rollout_io import encoded, publish
from tacmind_rollout import checksum, read

CASES = {"D_SHORT": ("D", "short", "intact"), "D_CUR": ("D", "current", "intact")}


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "table3_direct_temporal_20261231_010101"
    (run/"control").mkdir(parents=True)
    publish(run/"control/protocol.json", dict(run_id=run.name, training_revision="0"*40,
                                              banks={"short": "e"*64, "current": "9"*64}))
    return run


@pytest.fixture
def fixtures(monkeypatch):
    # Reuse the sealed ST unit fixture (five synthetic commands, three loaded
    # target states and timeout), without modifying the shared tests or running
    # any of their clients. Its mock worker only returns deterministic arrays.
    s = spec_from_file_location("st_fixtures", ROOT / "tests/casr_st/rollout/test_st_rollout.py")
    f = module_from_spec(s)
    s.loader.exec_module(f)
    f.CASES, f.consumer, f.contract, f.score = CASES, consumer, contract, score
    f.verify_response = verify_response
    old_grant = f.grant

    def grant(run, mode, scene=9000):
        key = old_grant(run, mode, scene)
        if mode == "D_CUR":
            key["cache_sha256"] = "9"*64
        return key

    f.grant = grant

    def checked(client, t, packet):
        assert set(packet) == {"state", "length", "rgb", "touch"}
        client.calls.append(t)
        mode = client.job["mode"]
        times = [t] if mode == "D_CUR" else [max(0, i) for i in range(t-16, t+1)]
        np.testing.assert_array_equal(packet["rgb"][:, 0, 0, 0, 0], times)
        np.testing.assert_array_equal(packet["touch"][:, 0, 0, 0], [max(0, i) for i in range(t-31, t+1)])
        assert packet["length"] == min(31, t)
        return f.response(client.job["scene"], t, mode)

    f.Client.plan = checked
    monkeypatch.setenv("CASR_PACKAGE_SHA256", "6"*64)
    monkeypatch.setattr(consumer, "renderer", lambda: dict(name="test-cpu-only"))
    return f


@pytest.mark.parametrize("mode", CASES)
def test_assignment_and_historical_rejection(run, fixtures, monkeypatch, mode):
    job = fixtures.grant(run, mode)
    registry = dict(split_sha256=job["split_sha256"])
    publish(run/"control/scenes.json", registry)
    monkeypatch.setattr(contract, "SCENES_SHA256", hashlib.sha256(encoded(registry)).hexdigest())
    row = {k: job[k] for k in ("config_hash", "train_hash", *contract.VARIANT)}
    monkeypatch.setattr(contract.adaptive_plan, "authorize", lambda *args: row)
    signed = contract.authorize(run, job, registry)
    response = fixtures.Client(job).reset("recog07", mode, job["seed"], job["scene"])
    assert contract.handshake(response, job, signed) == contract.identity(job)
    for field in ("cache_sha256", "protocol_sha256", "split_sha256", "train_revision",
                  "config_hash", "train_hash"):
        with pytest.raises(ValueError):
            contract.authorize(run, dict(job, **{field: "1"*len(job[field])}), registry)
    for patch in (dict(mode="D_SPAVG"), dict(mode="D"), dict(mode="NF_SHORT"),
                  dict(scene=9005), dict(scene=9115), dict(seed=3), dict(seed=True),
                  dict(parent_mode="NF"), dict(visual_sampling="long"), dict(spatial_rule="avg")):
        with pytest.raises(ValueError):
            contract.output(run, dict(job, **patch))
    for patch in (dict(revision="1"*40), dict(bank_sha256="2"*64), dict(checkpoint_sha256="3"*64),
                  dict(input_spec=dict(parent_mode="D"))):
        with pytest.raises(ValueError):
            contract.handshake(dict(response, **patch), job, signed)
    monkeypatch.delenv("CASR_DIRECT_TEMPORAL")
    with pytest.raises(ValueError, match="inactive"):
        contract.identity(job)


@pytest.mark.parametrize("mode", CASES)
def test_ticks_and_wire(run, fixtures, mode):
    job = fixtures.grant(run, mode, 9114)
    for seed in range(3):
        for scene in (*range(9000, 9005), *range(9100, 9115)):
            contract.output(run, dict(job, scene=scene, seed=seed,
                                      out=str(run/"rollout"/"recog07"/f"{mode}_s{seed}"/str(scene))))
    for t in range(552):
        meta = contract.indices(t, mode)
        seq = [max(0, i) for i in range(t-16, t)]
        assert meta["valid"] is (t > 0) and meta["length"] == min(31, t)
        assert meta["history_source_indices"] == ([t]*4 if mode == "D_CUR" else seq)
        assert meta["rgb_indices"] == ([t]*17 if mode == "D_CUR" else seq+[t])
        assert meta["wire_rgb_indices"] == ([t] if mode == "D_CUR" else seq+[t])
        assert meta["uses_touch"] and meta["wire_touch_indices"] == meta["touch_indices"]
        assert meta["touch_indices"] == [max(0, i) for i in range(t-31, t+1)]
    rows, tx, rx = [], set(), {}
    for t in range(37):
        state = np.full(9, t, np.float32)
        rgb = np.full((2, 256, 256, 3), t, np.uint8)
        pads = np.full((2, 28, 16), t, np.uint8)
        rows = [*rows[-31:], (state, rgb, pads)]
        if t % 4:
            continue
        if mode == "D_CUR":  # accessing an old image or its shape here is a bug
            rows = [(s, None, p) for s, _, p in rows[:-1]] + rows[-1:]
        pkt = consumer.pack(rows, t, job)
        msg, frames, tx = wire.encode_packet(pkt, mode, tx)
        assert len(msg["frames"]) == (1 if mode == "D_CUR" else 17)
        assert frames["touch"].shape == (32, 2, 28, 16)
        with pytest.raises(ValueError):
            wire.decode_packet(dict(msg, input_spec={}), dict(frames), mode, rx)
        decoded, rx = wire.decode_packet(msg, frames, mode, rx)
        for k, v in pkt.items():
            np.testing.assert_array_equal(decoded[k], v)
    response = fixtures.response(job["scene"], 4, mode)
    assert verify_response(response, job, 4)["gates"].shape == (20, 16, 3)
    with pytest.raises(ValueError, match="noise"):
        verify_response(response, job, 0)
    for channel, value in enumerate((-1, .1, -1)):
        altered = response["gates"].copy()
        altered[19, 15, channel] = value
        with pytest.raises(ValueError, match="gates"):
            verify_response(dict(response, gates=altered), job, 4)


@pytest.mark.parametrize("mode", CASES)
def test_capture_and_terminal_preservation(run, fixtures, monkeypatch, mode):
    folder, done = fixtures.captured(run, monkeypatch, mode)
    assert done["ok"] and done["archive_complete"] and not done["success"]
    res = score.score(folder)
    assert res["episode"]["correct_lift"] == 1 and res["episode"]["tactile_path"] == 1
    assert res["episode"]["success"] is False and res["episode"]["reason"] == "policy time limit"
    assert res["checks"]["verified_input_packets"] == 2
    first, last = read(folder/"requests.json")
    assert (first["executed"], last["executed"]) == (4, 1)
    assert last["wire_rgb_indices"] == ([4] if mode == "D_CUR" else [0]*13+[1, 2, 3, 4])
    assert (first["input_sha256"]["rgb"] == first["wire_sha256"]["rgb"]) is (mode == "D_SHORT")
    assert first["wire_sha256"]["touch"] == first["input_sha256"]["touch"]
    assert not (run/"queue_T01/active.json").exists()
    with pytest.raises(ValueError):
        contract.output(run, fixtures.grant(run, mode))
    # Even a rewritten manifest must not hide a wrong hash for one current view.
    last["wire_sha256"]["rgb"] = "0"*64
    (folder/"requests.json").write_bytes(encoded([first, last]))
    receipt = read(folder/"completed.json")
    receipt["sha256"]["requests.json"] = checksum(folder/"requests.json")
    (folder/"completed.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="fingerprint"):
        score.score(folder)


def test_gap_preserves_failure(run, fixtures, monkeypatch):
    folder, done = fixtures.captured(run, monkeypatch, "D_CUR", gap=True)
    assert not done["ok"] and done["official_valid"] and not done["archive_complete"]
    assert not done["success"] and (folder/"failed.json").is_file()
    assert (run/"queue_T01/active.json").exists()
    with pytest.raises(ValueError):
        contract.output(run, fixtures.grant(run, "D_CUR"))
    assert score.recover_score(folder)["episode"]["correct_lift"] == 1
    (folder/"trajectory.npz").rename(folder/"fixture_gap.npz")
    assert score.recover_score(folder)["episode"]["correct_lift"] is None


@pytest.mark.parametrize("mode", CASES)
def test_h264_and_archive_roundtrip(run, fixtures, monkeypatch, mode):
    pytest.importorskip("av")
    if not all(shutil.which(cmd) for cmd in ("tar", "zstd")):
        pytest.skip("tar and zstd required for archival test")
    from casr_direct_temporal.sim.verify import verify
    folder, done = fixtures.captured(run, monkeypatch, mode)
    suffix = folder.relative_to(run/"rollout")
    media = run/"media"/suffix
    bundle = run/"evidence"/suffix.with_suffix(".tar.zst")
    result = score.media(folder, media)
    info = score.archive(folder, bundle)
    assert info["members"] == len(done["sha256"])+1 and info["verified"]
    assert score.media(folder, media) == result
    assert verify(folder, media)["raw_evidence"] == "local"
    (folder/"raw").rename(run/"preserved_mock_raw")
    assert verify(folder, media)["raw_evidence"] == "indexed_only"
    proof = verify(folder, media, bundle, info["sha256"])
    assert proof["correct_lift"] == 1 and proof["success"] is False
    assert proof["raw_evidence"] == "archive_verified" and proof["decoded_frames"] == 6
    assert proof["movie_sha256"] == result["video"]["sha256"] and proof["pts_checked"]
    with pytest.raises(ValueError, match="archive digest"):
        verify(folder, media, bundle, "0"*64)
    result["episode"]["correct_lift"] = 0
    (media/"score.json").write_bytes(encoded(result))
    with pytest.raises(ValueError, match="trajectory differ"):
        verify(folder, media)
