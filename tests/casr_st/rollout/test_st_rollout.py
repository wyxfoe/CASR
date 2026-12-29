"""CPU fixtures for the native observer, offline evidence and the real Unix client codec."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import adaptive_client as wire
from adaptive_tac_scenes import OBJECTS
from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, STATES
from recog07_freeze_report_trace import preprocess as offline_preprocess
from recog07_freeze_rollout_io import (RawWriter, SHAPES, encoded, observation as replay_observation,
                                      publish, raw_arrays, sha_array)
from casr_st.rollout import consumer, contract, score
from casr_st.rollout.archive import verify_response
from tacmind_rollout import checksum, preprocess, read

# Independent contract oracle. No parent, cache or sampling inference from shape.
CASES = {
    "V_SPAVG": ("V", "long", "avg"), "D_SPAVG": ("D", "long", "avg"),
    "NF_SPAVG": ("NF", "long", "avg"), "V_SHORT": ("V", "short", "intact"),
    "NF_SHORT": ("NF", "short", "intact"),
}


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "st44_45_20261230_010101"
    (path / "control").mkdir(parents=True)
    publish(path / "control/protocol.json", dict(run_id=path.name))
    return path


def grant(run, mode="NF_SHORT", scene=9000):
    job = dict(task="recog07", mode=mode, scene=scene, seed=1, revision="a"*40, parent_mode=CASES[mode][0],
               visual_sampling=CASES[mode][1], spatial_rule=CASES[mode][2],
               ablation_id=mode, attempt=1, checkpoint_sha256="b"*64, run_id=run.name,
               protocol_sha256=checksum(run / "control/protocol.json"), split_sha256="c"*64,
               config_hash="d"*64, cache_sha256="e"*64, train_hash="f"*64, train_revision="0"*40)
    return dict(job, out=str(contract.location(run, job)))


@pytest.mark.parametrize("changed", [dict(mode="NF"), dict(mode="V"), dict(mode="Full"), dict(seed=True),
                                    dict(mode="D_SHORT"), dict(mode="V_CUR"), dict(mode="NF_SHARED"),
                                    dict(visual_sampling="long"), dict(spatial_rule="avg"),
                                    dict(scene=9005), dict(scene=9115), dict(train_seed=0), dict(scene_seed=9100),
                                    dict(task="recog/07"), dict(parent_mode="V"),
                                    dict(ablation_id="NF_POST"), dict(out="/tmp/foreign"), dict(attempt=0)])
def test_denied_key_never_enters(run, changed):
    with pytest.raises(ValueError):
        contract.output(run, dict(grant(run), **changed))


def test_authorization_and_occupied_outputs(run, monkeypatch):
    job = grant(run)
    reg = dict(split_sha256=job["split_sha256"])
    publish(run / "control/scenes.json", reg)
    monkeypatch.setattr(contract, "SCENES_SHA256", hashlib.sha256(encoded(reg)).hexdigest())
    calls = []

    def authorize(*args):
        calls.append(args)
        return {k: job[k] for k in ("config_hash", "train_hash")}

    monkeypatch.setattr(contract.adaptive_plan, "authorize", authorize)
    assert contract.authorize(run, job, reg)["train_hash"] == job["train_hash"]
    assert calls == [(run, "recog07", "NF_SHORT", 1, 9000)]
    for field in ("protocol_sha256", "split_sha256", "train_hash", "config_hash"):
        with pytest.raises(ValueError):
            contract.authorize(run, dict(job, **{field: "1"*64}), reg)
    path = contract.output(run, job)
    path.parent.mkdir(parents=True)
    path.symlink_to(run / "missing")
    with pytest.raises(ValueError):
        contract.output(run, job)
    path.unlink()
    path.mkdir()
    with pytest.raises(ValueError):
        contract.output(run, job)


def test_resident_queue_preserves_failed_claim(run):
    directory = run / "queue_T01"
    directory.mkdir()
    job = grant(run)
    publish(directory / "ready.json", job)

    def complete(item):
        assert job == item == read(directory / "active.json")
        assert not (directory / "ready.json").exists()
        (directory / "STOP").touch()
        signed = contract.provenance(job)
        receipt = dict(contract.identity(job), **signed, official_valid=True, archive_complete=True,
                       success=False, dispatched=dict(signed, attempt=1, order=None))
        folder = Path(job["out"])
        folder.mkdir(parents=True)
        publish(folder / "completed.json", receipt)
        return receipt

    consumer.consume(run, directory, complete)
    done = read(directory / "done.json")
    assert done["ok"] and not done["success"]
    assert not (directory / "active.json").exists()
    (directory / "STOP").unlink()
    (directory / "done.json").rename(directory / "first.json")
    publish(directory / "ready.json", dict(job, mode="V"))
    with pytest.raises(ValueError):
        consumer.consume(run, directory, complete)
    assert not read(directory / "done.json")["ok"] and (directory / "active.json").exists()
    with pytest.raises(ValueError, match="reconciliation"):
        consumer.consume(run, directory, complete)


def response(scene, t, mode):
    raw = json.dumps((0, "recog/07", scene, t, "sample")).encode()
    seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    eps = torch.randn(16, 8, generator=torch.Generator(device="cpu").manual_seed(seed)).numpy()
    gates = np.full((20, 16, 3), .5, np.float32)
    if CASES[mode][0] != "D":
        gates[..., 0] = -1
    if CASES[mode][0] != "NF":
        gates[..., 1] = -1
    target = np.zeros((16, 8), np.float32)
    target[:, 0] = (np.arange(16)+t)/1000
    return dict(target=target, noise=eps, gates=gates, latency_ms=1.25)


class Client:
    def __init__(self, job):
        self.job = job
        self.calls = []

    def reset(self, task, mode, seed, scene):
        assert (task, mode, seed, scene) == tuple(self.job[k] for k in ("task", "mode", "seed", "scene"))
        return dict(contract.identity(self.job), bank_sha256=self.job["cache_sha256"])

    def plan(self, t, packet):
        mode = self.job["mode"]
        self.calls.append(t)
        assert packet["length"] == min(t, 31)
        offsets = range(16, 0, -1) if CASES[mode][1] == "short" else range(31, 0, -2)
        rgb = [max(0, t-j) for j in offsets] + [t]
        np.testing.assert_array_equal(packet["rgb"][:, 0, 0, 0, 0], rgb)
        if CASES[mode][0] == "V":
            assert "touch" not in packet
        else:
            np.testing.assert_array_equal(packet["touch"][:, 0, 0, 0], [max(0, i) for i in range(t-31, t+1)])
        return response(self.job["scene"], t, mode)


def observation(i):
    return {"observation.state": torch.zeros(9),
            **{"observation.images."+k: torch.full((4, 4, 3), i, dtype=torch.uint8) for k in SHAPES}}


@pytest.mark.parametrize("mode", CASES)
def test_inputs_noise_and_prefix(run, mode):
    job = grant(run, mode, scene=9114)
    client = Client(job)
    runner = consumer.Runner(client, contract.identity(job))
    gate = consumer.native.Episode(contract.output(run, job), runner)
    with pytest.raises(ValueError):
        runner.reset()
    gate.enter(9114, runner)
    runner.reset()
    for t in range(37):
        action = runner.select_action(observation(t))
        assert action[0, 0].item() == np.float32(t/1000)
    assert client.calls == list(range(0, 37, 4))
    assert runner.requests[-1]["history_source_indices"] == (
        list(range(20, 36)) if CASES[mode][1] == "short" else list(range(5, 36, 2)))
    assert runner.requests[-1]["uses_touch"] == (CASES[mode][0] != "V")
    assert runner.requests[-1]["noise_key"] == [0, "recog/07", 9114, 36, "sample"]
    assert ("touch" in runner.requests[-1]["wire_sha256"]) == (CASES[mode][0] != "V")
    assert runner.requests[0]["valid"] is False
    assert runner.requests[0]["length"] == 0
    assert runner.requests[1]["valid"] is True
    assert runner.requests[1]["length"] == 4
    assert runner.requests[-1]["length"] == 31
    assert len(runner.pending) == 3
    with pytest.raises(ValueError):
        gate.enter(9114, runner)
    with pytest.raises(ValueError, match="noise"):
        verify_response(response(9113, 4, mode), job, 4)
    unexpected = response(9114, 4, mode)
    unexpected["gates"][0, 0, 0] = -1. if CASES[mode][0] == "D" else .5
    with pytest.raises(ValueError, match="gates"):
        verify_response(unexpected, job, 4)


def captured(run, monkeypatch, mode="NF_SHORT", *, gap=False):
    """Five commands, a loaded three-state lift and an official timeout before placement."""
    job = grant(run, mode)
    client = Client(job)
    init = {k: np.zeros(s, np.float32) for k, s in STATES.items() if k not in ("time", "sim_step")}
    for k in ("robot_base", "ee", "objects", "destination"):
        init[k][..., 3] = 1.
    init["objects"][:, 0] = [-.1, 0, .1]
    init["destination"][1] = -.24
    positions = np.vstack([init["objects"], init["destination"]])[:, :3]
    poses = {k: dict(position=p.tolist()) for k, p in zip(OBJECTS, positions)}
    layout = dict(scene=9000, group="T1", poses=poses, permutation="012", target_slot=1)
    reg = dict(scenes=[layout], schedules={"T1": dict(seeds=[9000])}, source={})
    monkeypatch.setenv("CASR_GIT_REVISION", "1"*40)
    monkeypatch.setattr(consumer, "Client", lambda path: nullcontext(client))
    monkeypatch.setattr(consumer, "authorize",
                        lambda *args: {k: job[k] for k in contract.PROVENANCE})

    def evaluate(app, root, gate, rec, metadata, schedule):
        runner, folder = rec.runner, gate.folder
        assert "layout" not in runner.g and rec.info["layout"] == layout
        gate.enter(9000, runner)
        gate.check_initialization(9000)
        runner.reset()
        rec.started = True
        rec.raw = RawWriter(folder)
        rec.journal = (folder / "events.jsonl").open("xb")
        limits = [[-2, 2]]*7
        arm = dict(arm_position_limits=limits, arm_joint_names=JOINTS[:7], state_names=JOINTS,
                   observations="pre-action", arm_scale=[1]*7, arm_offset=[0]*7)
        gripper = dict(joint_names=JOINTS[7:], closed=[0., 0.], open=[.04, .04])
        align = dict(matching_control_and_camera_episodes=80)
        rec.info.update(initial=init, reset=init, shapes=SHAPES, dt=.05, physics_dt=.01,
                        decimation=5, first_counter=7, arm_limits=limits, score={}, alignment=align,
                        scene_keys=SCENE_KEYS, joint_names=JOINTS, object_names=OBJECTS[:3],
                        filters=OBJECTS[:3], quaternion="wxyz", destination="bowl",
                        contract=dict(joint_action=arm, gripper_action=gripper))
        publish(folder / "reset.json", rec.info)
        for i in range(6):
            rec.raw.append(i, 7+i, {k: np.full(s, i, np.uint8) for k, s in SHAPES.items()})
            state = dict(init, sim_step=7+i)
            if i:
                state.update(arm_processed=action[0, :7].numpy(), finger_processed=np.full(2, .02, "f"))
            if 1 <= i <= 3:
                state["objects"] = init["objects"].copy()
                state["objects"][1, 2] = .02
                state["gel_force_w"] = init["gel_force_w"].copy()
                state["gel_force_w"][:, 0, 1, 2] = 1.
            rec.states.append(state)
            if i < 5:
                action = runner.select_action(observation(i))
                rec.command(action, action, action)
                rec.goals.append(dict(success=False))
                runner.requests[-1]["executed"] += 1
        rec.terminal = True
        if gap:
            rec.gap("auxiliary", OSError("recording gap"))
        clipping = dict(clipped_steps=0, arm_steps=0, gripper_steps=0)
        row = dict(seed=9000, success=False, terminated=False, truncated=True, steps=5,
                   reason="policy time limit", status="completed", goal_status=rec.goals[-1],
                   recording_alignment=align, elapsed_seconds=1., action_clipping=clipping,
                   perturbation=dict(enabled=False))
        report = dict(score_complete=True, status="completed", successes=0, episodes_completed=1,
                      episodes_requested=1, control_hz=20, replan_hz=5, replan_every_steps=4,
                      suite="tac_recog", task_id=7, backend="gsmini", seeds=[9000], seed_start=9000,
                      max_steps=552, score_type="nominal", scene_reset="fresh_per_seed", train_seed=1,
                      model=mode, revision=job["revision"], checkpoint_sha256=job["checkpoint_sha256"],
                      episodes=[row], success_contract={})
        publish(folder / "results.json", report)

    monkeypatch.setattr(consumer.native, "evaluate_one", evaluate)
    queue = run / "queue_T01"
    queue.mkdir()
    publish(queue / "ready.json", job)

    def execute(item):
        (queue / "STOP").touch()
        return consumer.execute(run, item, None, run, "fixture.sock", reg, {}, consumer.source_hashes(), {})

    if gap:
        with pytest.raises(ValueError, match="incomplete archive"):
            consumer.consume(run, queue, execute)
    else:
        consumer.consume(run, queue, execute)
    return Path(job["out"]), read(queue / "done.json")


@pytest.mark.parametrize("mode", CASES)
def test_score_timeout_and_lift_independently(run, monkeypatch, mode):
    folder, done = captured(run, monkeypatch, mode)
    assert done["ok"] and done["official_valid"] and done["archive_complete"]
    result = score.score(folder)
    ep = result["episode"]
    assert ep["success"] is False and ep["reason"] == "policy time limit"
    assert ep["correct_lift"] == 1 and ep["target_lift_i"] == 1
    assert ep["tactile_path"] == int(CASES[mode][0] != "V")
    assert result["checks"]["verified_input_packets"] == 2
    assert all(ep[k] == done[k] for k in contract.PROVENANCE)
    requests = read(folder / "requests.json")
    assert requests[-1]["executed"] == 1
    assert requests[0]["rgb_indices"] == [0]*17
    assert requests[-1]["rgb_indices"] == (
        [0]*13 + [1, 2, 3, 4] if CASES[mode][1] == "short" else [0]*14 + [1, 3, 4])
    assert result["objects"][1]["cap"] == "cap_horizontal" and result["objects"][1]["lift_i"] == 1
    assert result["receipt_sha256"] == checksum(folder / "completed.json")
    assert result["native_sha256"] == checksum(folder / "results.json")
    assert not any(result["checks"]["official_recheck_disagreements"].values())
    (folder / "raw/agentview.rgb").unlink()
    with pytest.raises(ValueError, match="incomplete scene"):
        score.score(folder)
    assert score.recover_score(folder)["episode"]["correct_lift"] == 1


def test_failure_never_reissued_and_lift_unknown_on_missing_trajectory(run, monkeypatch):
    folder, done = captured(run, monkeypatch, gap=True)
    assert not done["ok"] and done["official_valid"] and not done["archive_complete"]
    assert not done["success"] and (folder / "failed.json").exists()
    assert (run / "queue_T01/active.json").exists()
    with pytest.raises(ValueError):
        contract.output(run, grant(run))
    assert score.recover_score(folder)["episode"]["correct_lift"] == 1
    (folder / "trajectory.npz").unlink()
    partial = score.recover_score(folder)
    assert partial["episode"]["correct_lift"] is None and partial["episode"]["success"] is False
    (folder / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="changed evidence"):
        score.recover_score(folder)


def test_video_and_archive_cli_keep_all_raw_evidence(run, monkeypatch):
    pytest.importorskip("av")
    folder, done = captured(run, monkeypatch)
    media = run / "media/recog07/NF_SHORT_s1/9000"
    archive = run / "evidence/recog07/NF_SHORT_s1/9000.tar.zst"
    args = ["score", "--out", str(folder), "--media", str(media)]
    if shutil.which("zstd"):
        args.extend(["--archive", str(archive)])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "argv", args)
    score.main()
    result = read(media / "score.json")
    assert result["video"]["decoded_frames"] == 6 and result["video"]["fps"] == 20
    assert result["video"]["pts_checked"] and result["video"]["sha256"] == checksum(media / "video.mp4")
    assert result["video"]["width"] == 1280 and result["video"]["height"] == 720
    if "--archive" in args:
        assert archive.stat().st_size > 0
    before = checksum(media / "score.json")
    score.main()
    assert checksum(media / "score.json") == before
    assert all(checksum(folder / p) == h for p, h in done["sha256"].items())
    result["episode"]["correct_lift"] = 0
    (media / "score.json").write_bytes(encoded(result))
    with pytest.raises(ValueError, match="changed media score"):
        score.main()


def test_unsealed_verdict_without_retry_or_fabricated_receipt(run, monkeypatch):
    folder, _ = captured(run, monkeypatch)
    for name in ("completed.json", "trace.json", "goals.json"):
        (folder / name).unlink()
    with pytest.raises(ValueError, match="missing original receipt"):
        score.score(folder)
    partial = score.recover_score(folder)
    assert partial["episode"]["success"] is False and partial["episode"]["correct_lift"] == 1
    assert partial["evidence_level"] == "unsealed_native" and partial["receipt_sha256"] is None
    assert not (folder / "completed.json").exists()
    with pytest.raises(ValueError):
        contract.output(run, grant(run))
    original = read(folder / "results.json")
    (folder / "results.json").write_bytes(encoded(dict(original, score_complete=False)))
    with pytest.raises(ValueError):
        score.recover_score(folder)


def test_duplicate_grant_member_is_never_consumed(run):
    directory = run / "queue_T01"
    directory.mkdir()
    (directory / "ready.json").write_text('{"seed":0,"seed":1}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        consumer.consume(run, directory, pytest.fail)
    assert not read(directory / "done.json")["ok"] and (directory / "active.json").exists()


@pytest.mark.parametrize("mode", CASES)
def test_worker_handshake_rejects_other_deployment_or_incomplete_identity(run, mode):
    job = grant(run, mode)
    signed = contract.provenance(job)
    reply = dict(contract.identity(job), bank_sha256=job["cache_sha256"])
    assert contract.handshake(reply, job, signed) == contract.identity(job)
    for k in (*contract.VARIANT, "bank_sha256"):
        with pytest.raises(ValueError):
            contract.handshake({f: v for f, v in reply.items() if f != k}, job, signed)
    for k, v in (("checkpoint_sha256", "0"*64), ("revision", "0"*40), ("bank_sha256", "0"*64),
                 ("cache_sha256", "0"*64), ("protocol_sha256", "0"*64), ("train_hash", "0"*64),
                 ("config_hash", "0"*64),
                 ("train_revision", "1"*40), ("run_id", "st44_45_20261230_000000"),
                 ("seed", 0), ("scene", 9001), ("split_sha256", "0"*64)):
        with pytest.raises(ValueError):
            contract.handshake(dict(reply, **{k: v}), job, signed)
    for other in CASES.keys() - {mode}:
        foreign = dict(contract.identity(grant(run, other)), bank_sha256=job["cache_sha256"])
        with pytest.raises(ValueError):
            contract.handshake(foreign, job, signed)


@pytest.mark.parametrize("mode", CASES)
def test_all_scenes_and_strict_clock(run, mode):
    for scene in (*range(9000, 9005), *range(9100, 9115)):
        for seed in range(3):
            job = dict(grant(run, mode, scene), seed=seed)
            job["out"] = str(contract.location(run, job))
            assert contract.output(run, job) == Path(job["out"])
    for t in (0, 1, 4, 15, 16, 30, 31, 32, 52, 548):
        expected = [max(0, t-i) for i in (range(16, 0, -1) if mode.endswith("SHORT") else range(31, 0, -2))]
        row = contract.indices(t, mode)
        assert row["history_source_indices"] == expected
        assert row["rgb_indices"] == row["wire_rgb_indices"] == expected + [t]
        assert row["current_indices"] == [t]*4
        assert row["touch_indices"] == [max(t-i, 0) for i in range(31, -1, -1)]
        assert row["wire_touch_indices"] == ([] if mode.startswith("V_") else row["touch_indices"])
        assert row["length"] == min(t, 31) and row["valid"] is bool(t)
        assert not t or max(row["history_source_indices"]) < t


def test_packing_checks_source_independently_of_declared_sampling(run, monkeypatch):
    job = grant(run)
    rows = [(np.full(9, i, "f"), np.full((2, 256, 256, 3), i, "u1"),
             np.stack([np.full((28, 16), i+j*40, "u1") for j in range(2)])) for i in range(1, 33)]
    pack = consumer.pack_history

    def wrong_window(history, *, visual_sampling):
        assert visual_sampling == "short"
        return pack(history, visual_sampling="long")

    def swapped_pads(history, *, visual_sampling):
        packet = pack(history, visual_sampling=visual_sampling)
        return dict(packet, touch=packet["touch"][:, ::-1])

    for broken, name in ((wrong_window, "rgb"), (swapped_pads, "touch")):
        monkeypatch.setattr(consumer, "pack_history", broken)
        with pytest.raises(ValueError, match="frames differ from source: "+name):
            consumer.pack(rows, 32, job)
    native = contract.native_indices
    monkeypatch.setattr(contract, "native_indices", lambda t, mode: native(t, "NF_SPAVG"))
    with pytest.raises(ValueError, match="sampling indices"):
        consumer.pack(rows, 32, job)


@pytest.mark.parametrize("change", ["rgb_indices", "touch_indices", "current_indices", "history_source_indices",
                                    "wire_rgb_indices", "wire_touch_indices", "noise_key", "valid", "length",
                                    "wire_sha256", "protocol_sha256", "cache_sha256", "visual_sampling"])
def test_rehashed_but_inconsistent_request_is_rejected(run, monkeypatch, change):
    folder, _ = captured(run, monkeypatch)
    records = read(folder / "requests.json")
    req = records[1]
    if isinstance(req[change], list):
        req[change][0] += 1
    elif change == "valid":
        req[change] = False
    elif change == "length":
        req[change] = 3
    elif change == "wire_sha256":
        req[change]["rgb"] = "0"*64
    elif change == "visual_sampling":
        req[change] = "long"
    else:
        req[change] = "0"*64
    (folder / "requests.json").write_bytes(encoded(records))
    receipt = read(folder / "completed.json")
    receipt["sha256"]["requests.json"] = checksum(folder / "requests.json")
    (folder / "completed.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError):
        score.score(folder)


def test_dispatch_mismatch_leaves_claim(run):
    directory = run / "queue_T01"
    directory.mkdir()
    job = grant(run)
    publish(directory / "ready.json", job)

    def mismatch(item):
        signed = dict(contract.provenance(item), cache_sha256="0"*64)
        return dict(contract.identity(job), **signed, official_valid=True, archive_complete=True, success=False,
                    dispatched=dict(signed, attempt=1, order=None))

    with pytest.raises(ValueError, match="receipt differs"):
        consumer.consume(run, directory, mismatch)
    assert read(directory / "active.json") == job and not read(directory / "done.json")["ok"]


@pytest.mark.parametrize("mode", CASES)
def test_unix_client_reset_and_incremental_packets(run, mode, monkeypatch, source_rows):
    """Carry the real mode unchanged across select, encoding and decoding. No inference service."""
    monkeypatch.chdir(run)
    observations, _, old = source_rows
    job = grant(run, mode, old[0]["scene"] if old else 9000)
    ticks = range(0, 53, 4)

    def receive(listener):
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(10)
            select, payload = wire.read(conn)
            assert not payload and select["op"] == "select"
            assert all(select[k] == job[k] for k in ("task", "mode", "seed", "scene"))
            wire.write(conn, dict(contract.identity(job), bank_sha256=job["cache_sha256"]))
            previous, received = {}, []
            for t in ticks:
                meta, data = wire.read(conn)
                assert meta["op"] == "plan" and meta["t"] == t
                assert meta["input_spec"] == {k: job[k] for k in contract.VARIANT}
                assert len(meta["frames"]) == 17 and len(meta["new"]) < 17
                packet, previous = wire.decode_packet(meta, data, mode, previous)
                assert ("touch" in packet) == (CASES[mode][0] != "V")
                assert packet["length"] == min(t, 31)
                received.append({k: sha_array(x) for k, x in packet.items()})
                result = response(job["scene"], t, mode)
                latency = result.pop("latency_ms")
                wire.write(conn, dict(t=t, latency_ms=latency, checksum={
                    k: wire.fingerprint(v) for k, v in result.items()}), **result)
            return received

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, ThreadPoolExecutor(1) as pool:
        listener.bind("wire.sock")
        listener.settimeout(10)
        listener.listen(1)
        pending = pool.submit(receive, listener)
        with wire.Client("wire.sock") as client:
            client.sock.settimeout(10)
            client.prior = {"stale"}
            reply = client.reset("recog07", mode, job["seed"], job["scene"])
            key = contract.handshake(reply, job, contract.provenance(job))
            assert not client.prior
            runner = consumer.Runner(client, key)
            consumer.native.Episode(contract.output(run, job), runner).enter(job["scene"], runner)
            runner.reset()
            for frame in observations:
                runner.select_action(frame)
        assert pending.result() == [r["wire_sha256"] for r in runner.requests]
        for r in runner.requests:
            if old and CASES[mode][1] == "long":
                assert r["input_sha256"] == old[r["t"]]["input_sha256"]


@pytest.fixture(scope="module")
def source_rows():
    """Private evidence is opt-in. The public case uses distinct view and pad content."""
    source = os.environ.get("CASR_ST_REPLAY_SCENE")
    if source:
        folder = Path(source)
        receipt = contract.read(folder / "completed.json")
        assert receipt["task"] == "recog07" and receipt["mode"] == "NF"
        assert receipt["official_valid"] and receipt["archive_complete"] and receipt["steps"] > 52
        for name in ("frames.json", "trajectory.npz", "requests.json", "results.json"):
            assert checksum(folder / name) == receipt["sha256"][name]
        frames = contract.read(folder / "frames.json")
        raw = raw_arrays(folder, receipt["steps"]+1)
        with np.load(folder / "trajectory.npz", allow_pickle=False) as file:
            states = file["joints"]
        old = {r["t"]: r for r in contract.read(folder / "requests.json")}
    else:
        states = np.stack([np.full(9, i, "f") for i in range(53)])
        old = {}
    observations, reference = [], []
    for i in range(53):
        if source:
            pixels = {k: x[i].copy() for k, x in raw.items()}
            assert frames[i]["t"] == i
            assert frames[i]["sha256"] == {k: sha_array(v) for k, v in pixels.items()}
        else:
            pixels = {k: np.full((8, 8, 3), i+j*60, "u1") for j, k in enumerate(SHAPES)}
        observations.append(replay_observation(states[i], pixels))
        reference.append(offline_preprocess(pixels))
    return observations, reference, old


def test_replay_every_boundary_and_fingerprint(run, source_rows):
    """Independent source indexing for first, padded, saturated and wrapped histories."""
    cv2.setNumThreads(1)
    observations, reference, old = source_rows
    rows = [preprocess(obs) for obs in observations]
    for mode, (parent, window, _) in CASES.items():
        key = grant(run, mode)
        sent, received = set(), {}
        for t in (0, 1, 4, 15, 16, 30, 31, 32, 52):
            packet = consumer.pack(rows[max(0, t-31):t+1], t, key)
            age = range(31, 0, -2) if window == "long" else range(16, 0, -1)
            rgb = [max(0, t-i) for i in age]+[t]
            pads = [max(0, i) for i in range(t-31, t+1)]
            expected = dict(state=rows[t][0], length=np.int64(min(31, t)),
                            rgb=np.stack([reference[i][0] for i in rgb]),
                            touch=np.stack([reference[i][1] for i in pads]))
            hashes = {k: sha_array(x) for k, x in expected.items()}
            assert consumer.native.packet_hashes(packet, t, rows[t][0]) == hashes
            if t in old:
                assert hashes["touch"] == old[t]["input_sha256"]["touch"]
                if window == "long":
                    assert hashes == old[t]["input_sha256"]
                    assert old[t]["rgb_indices"] == rgb
            if parent == "V":
                del packet["touch"], hashes["touch"]
            meta, data, sent = wire.encode_packet(packet, mode, sent)
            if t == 0:
                with pytest.raises(ValueError):
                    wire.decode_packet(dict(meta, input_spec={}), dict(data), mode, received)
                damaged = data["rgb"].copy()
                assert len(damaged)
                damaged[0, 0, 0, 0, 0] ^= 1
                with pytest.raises(ValueError):
                    wire.decode_packet(meta, dict(data, rgb=damaged), mode, received)
            decoded, received = wire.decode_packet(meta, data, mode, received)
            assert {k: sha_array(x) for k, x in decoded.items()} == hashes
            assert meta["frames"] == [sha_array(x) for x in expected["rgb"]]


def test_renderer_cross_checks_pid_and_uuid_without_accessing_a_device(monkeypatch):
    pid = os.getpid()
    samples = [f"{pid}, GPU-leased\n{pid+1}, GPU-other\n", f"{pid+1}, GPU-leased\n",
               f"{pid}, GPU-other\n", f"{pid}, GPU-leased\n{pid}, GPU-other\n", ""]
    for i, rows in enumerate(samples):
        monkeypatch.setattr(consumer.subprocess, "check_output", lambda *a, **kw: rows)
        if i:
            with pytest.raises(ValueError, match="UUID lease"):
                consumer.verify_renderer("GPU-leased")
        else:
            consumer.verify_renderer("GPU-leased")


def test_nested_wire_identity_cannot_disagree_with_flat_fields(run):
    job = grant(run)
    signed = contract.provenance(job)
    reply = dict(input_spec={k: job[k] for k in contract.VARIANT}, bank_sha256=job["cache_sha256"],
                 **{k: job[k] for k in contract.IDENTITY})
    assert contract.handshake(reply, job, signed) == contract.identity(job)
    with pytest.raises(ValueError):
        contract.handshake(dict(reply, parent_mode="D"), job, signed)
    reply["input_spec"]["visual_sampling"] = "long"
    with pytest.raises(ValueError):
        contract.handshake(reply, job, signed)


def test_decline_old_or_linked_destinations_before_creation(run):
    folder = Path(grant(run)["out"])
    foreign = run.parent / "table3_20261230_010101"
    for target in (folder / "score.json", run / "rollout/other/foo", foreign / "media/score.json"):
        with pytest.raises(ValueError):
            score.safe_destination(target, folder)
    assert not foreign.exists() and not (run / "rollout").exists()
    (run / "linked").symlink_to(foreign)
    with pytest.raises(ValueError):
        score.safe_destination(run / "linked/video.mp4", folder)
    assert not foreign.exists()
