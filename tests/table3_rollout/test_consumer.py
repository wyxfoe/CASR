"""The only clients and native reports in these tests are CPU fixtures."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from adaptive_tac_scenes import OBJECTS
from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, STATES
from recog07_freeze_rollout_io import RawWriter, SHAPES, encoded, publish
from table3.rollout import consumer, contract, score
from table3.rollout.archive import verify_response
from tacmind_rollout import checksum, read


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "table3_20261230_010101"
    (path / "control").mkdir(parents=True)
    publish(path / "control/protocol.json", dict(run_id=path.name))
    return path


def grant(run, mode="NF_CUR", scene=9000):
    job = dict(task="recog07", mode=mode, scene=scene, seed=1, revision="a"*40, parent_mode=contract.PARENTS[mode],
               ablation_id=mode, attempt=1, checkpoint_sha256="b"*64, run_id=run.name,
               protocol_sha256=checksum(run / "control/protocol.json"), split_sha256="c"*64,
               config_hash="d"*64, cache_sha256="e"*64, train_hash="f"*64, train_revision="0"*40)
    return dict(job, out=str(contract.location(run, job)))


@pytest.mark.parametrize("changed", [dict(mode="NF"), dict(mode="V"), dict(mode="Full"), dict(seed=True),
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
    assert calls == [(run, "recog07", "NF_CUR", 1, 9000)]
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
        return dict(contract.identity(job), official_valid=True, archive_complete=True, success=False)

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
    gates[:, :, :2 if mode == "V_CUR" else 1] = -1.
    target = np.zeros((16, 8), np.float32)
    target[:, 0] = (np.arange(16)+t)/1000
    return dict(target=target, noise=eps, gates=gates, latency_ms=1.25)


class Client:
    def __init__(self, job):
        self.job = job
        self.calls = []

    def reset(self, task, mode, seed, scene):
        assert (task, mode, seed, scene) == tuple(self.job[k] for k in ("task", "mode", "seed", "scene"))
        return contract.identity(self.job)

    def plan(self, t, packet):
        mode = self.job["mode"]
        self.calls.append(t)
        assert packet["length"] == min(t, 31)
        rgb = [t] if mode in contract.CURRENT else [max(0, t-j) for j in range(31, 0, -2)] + [t]
        np.testing.assert_array_equal(packet["rgb"][:, 0, 0, 0, 0], rgb)
        if mode == "V_CUR":
            assert "touch" not in packet
        else:
            np.testing.assert_array_equal(packet["touch"][:, 0, 0, 0], [max(0, i) for i in range(t-31, t+1)])
        return response(self.job["scene"], t, mode)


def observation(i):
    return {"observation.state": torch.zeros(9),
            **{"observation.images."+k: torch.full((4, 4, 3), i, dtype=torch.uint8) for k in SHAPES}}


@pytest.mark.parametrize("mode", contract.PARENTS)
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
        [36]*4 if mode in contract.CURRENT else list(range(5, 36, 2)))
    assert runner.requests[-1]["uses_touch"] == (mode != "V_CUR")
    assert runner.requests[-1]["noise_key"] == [0, "recog/07", 9114, 36, "sample"]
    assert ("touch" in runner.requests[-1]["wire_sha256"]) == (mode != "V_CUR")
    assert len(runner.pending) == 3
    with pytest.raises(ValueError):
        gate.enter(9114, runner)
    with pytest.raises(ValueError, match="noise"):
        verify_response(response(9113, 4, mode), job, 4)
    unexpected = response(9114, 4, mode)
    unexpected["gates"][0, 0, 0] = .5
    with pytest.raises(ValueError, match="gates"):
        verify_response(unexpected, job, 4)


def captured(run, monkeypatch, mode="NF_CUR", *, gap=False):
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


@pytest.mark.parametrize("mode", contract.PARENTS)
def test_score_timeout_and_lift_independently(run, monkeypatch, mode):
    folder, done = captured(run, monkeypatch, mode)
    assert done["ok"] and done["official_valid"] and done["archive_complete"]
    result = score.score(folder)
    ep = result["episode"]
    assert ep["success"] is False and ep["reason"] == "policy time limit"
    assert ep["correct_lift"] == 1 and ep["target_lift_i"] == 1
    assert ep["tactile_path"] == int(mode != "V_CUR")
    assert result["checks"]["verified_input_packets"] == 2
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
    media = run / "media/recog07/NF_CUR_s1/9000"
    archive = run / "evidence/recog07/NF_CUR_s1/9000.tar.zst"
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
