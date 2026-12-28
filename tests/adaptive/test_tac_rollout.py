"""CPU contract fixtures. No simulator, training, socket or renderer."""
import hashlib
import json
from types import SimpleNamespace

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from adaptive_tac_archive import identity, indices, plan_arrays
from adaptive_tac_rollout import Episode, Runner, output, queue, settings
from adaptive_tac_scenes import TASK, key
from recog07_freeze_rollout_io import SENSORS, publish
from tacmind_rollout import read


def pack(rows):
    q, rgb, touch = zip(*rows)
    t = len(rows) - 1
    return dict(state=q[-1], rgb=np.stack([rgb[max(0, t-i)] for i in (*range(31, 0, -2), 0)]),
                touch=np.stack([touch[max(0, t-i)] for i in range(31, -1, -1)]),
                length=np.int64(t))


def native_noise(scene, t):
    encoded = json.dumps((0, "recog/07", scene, t, "sample")).encode()
    seed = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")
    return torch.randn(16, 8, generator=torch.Generator(device="cpu").manual_seed(seed)).numpy()


def observation(value, shape=(4, 4, 3)):
    return {"observation.state": torch.zeros(9),
            **{"observation.images."+k: torch.full(shape, value, dtype=torch.uint8) for k in SENSORS}}


class Client:
    def __init__(self, first, scene=9000):
        self.first, self.scene, self.calls = first, scene, []

    def plan(self, t, packet):
        self.calls.append(t)
        assert set(packet) == {"state", "rgb", "touch", "length"}
        assert packet["length"] == min(t, 31)
        for name in ("rgb", "touch"):
            selected = indices(t, "Full")[name+"_indices"]
            np.testing.assert_array_equal(packet[name].reshape(len(selected), -1)[:, 0],
                                          self.first + np.array(selected))
        target = np.zeros((16, 8), "f")
        target[:, 0] = (np.arange(16) + self.first + t) / 1000
        return dict(target=target, noise=native_noise(self.scene, t), latency_ms=1.25,
                    gates=np.full((20, 16, 3), .5, "f"))


def job(tmp_path, mode="Full"):
    return dict(**key(mode, 0, 9000), out=str(tmp_path / "rollout" / TASK / (mode+"_s0") / "9000"))


def test_resident_fresh_history_and_unconsumed_prefix(tmp_path):
    for mode, first, steps in [("Full", 3, 37), ("D", 128, 9)]:
        item = job(tmp_path, mode)
        runner = Runner(Client(first), pack, key(mode, 0, 9000))
        gate = Episode(output(item), runner)
        with pytest.raises(ValueError):
            runner.reset()
        gate.enter(9000, runner)
        gate.check_initialization(9000)
        runner.reset()
        assert not runner.history and not runner.pending and not runner.plans
        for t in range(steps):
            raw = runner.select_action(observation(t+first))
            assert raw.shape == (1, 8) and raw[0, 0].item() == np.float32((first+t)/1000)
        assert runner.client.calls == list(range(0, steps, 4))
        assert len(runner.pending) == 3
        assert runner.requests[0]["length"] == 0
        assert len(runner.history) == min(32, steps)
        for fn in (runner.reset, lambda: gate.enter(9000, runner),
                   lambda: gate.check_initialization(9000), lambda: output(item)):
            with pytest.raises(ValueError):
                fn()
        runner.finished = True
        with pytest.raises(ValueError):
            runner.select_action(observation(0))


def test_native_settings_are_single_scene_and_nominal(tmp_path):
    folder = output(job(tmp_path))
    g = dict(**key("Full", 0, 9000), checkpoint_sha256="f"*64, revision="r")
    schedule = dict(seeds=list(range(9000, 9005)), seed_start=9000, max_steps=552)
    opts, run = settings(tmp_path, folder, g, {}, schedule, SimpleNamespace(enabled=False), None)
    assert opts.seeds == [9000] and len(schedule["seeds"]) == 5
    assert run.checkpoint == tmp_path / "train/recog07/Full_s0/model.pt"
    assert run.policy(None, None)[1]["replan_every_steps"] == 4
    with pytest.raises(ValueError):
        settings(tmp_path, folder, g, {}, schedule, SimpleNamespace(enabled=True), None)


def test_worker_identity_and_shapes():
    g = dict(**key("Full", 0, 9000), checkpoint_sha256="f"*64, revision="r")
    assert identity(g, g) == g
    for change in (dict(scene=9001), dict(seed=False), dict(mode="D"),
                   dict(checkpoint_sha256="a"*64), dict(revision="wrong")):
        with pytest.raises(ValueError):
            identity(dict(g, **change), g)
    sample = dict(target=np.zeros((16, 8), "f"), noise=np.zeros((16, 8), "f"),
                  gates=np.ones((20, 16, 3), "f"), latency_ms=1)
    for change in (dict(target=np.full((16, 8), np.nan, "f")), dict(noise=np.zeros((8, 16), "f")),
                   dict(gates=np.full((20, 16, 3), -2, "f")), dict(latency_ms=float("inf"))):
        with pytest.raises(ValueError):
            plan_arrays(dict(sample, **change))


def test_queue_atomic_claim_and_failure_receipt(tmp_path):
    item = job(tmp_path)
    publish(tmp_path / "ready.json", item)

    def good(request):
        assert request == read(tmp_path / "active.json") == item
        assert not (tmp_path / "ready.json").exists()
        (tmp_path / "STOP").touch()
        return dict(success=False, steps=552, scene=request["scene"])

    queue(tmp_path, good)
    assert not (tmp_path / "active.json").exists()
    result = read(tmp_path / "done.json")
    assert result["ok"] and not result["success"]
    (tmp_path / "done.json").unlink()
    (tmp_path / "STOP").unlink()
    publish(tmp_path / "ready.json", dict(item, task="other"))
    with pytest.raises(ValueError):
        queue(tmp_path, good)
    assert not read(tmp_path / "done.json")["ok"]
    with pytest.raises(ValueError, match="reconciliation"):
        queue(tmp_path, good)


def test_occupied_or_indirect_output_never_starts(tmp_path):
    item = job(tmp_path)
    folder = output(item)
    folder.parent.mkdir(parents=True)
    folder.symlink_to(tmp_path / "not-yet-created")
    with pytest.raises(ValueError):
        output(item)
    with pytest.raises(ValueError):
        output(dict(item, out=str(tmp_path / "arbitrary")))


def fixture_archive(tmp_path, mode="Full", steps=5, gap=None, previous=None):
    """Fabricated arrays only. Use real runner, raw writer, trajectory writer and receipt path."""
    import time

    from adaptive_tac_archive import seal, write_plans
    from adaptive_tac_rollout import TimedRecorder
    from adaptive_tac_scenes import OBJECTS
    from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, STATES
    from recog07_freeze_rollout_io import SHAPES, RawWriter

    began = time.perf_counter()
    folder = output(job(tmp_path, mode))
    initial = {k: np.zeros(shape, "f") for k, shape in STATES.items() if k not in ("time", "sim_step")}
    for k in ("robot_base", "ee", "objects", "destination"):
        initial[k][..., 3] = 1
    initial["objects"][:, 0] = [.17, .11, .05]
    initial["destination"][1] = -.24
    coords = np.vstack([initial["objects"], initial["destination"]])[:, :3]
    poses = {name: dict(position=xyz.tolist()) for name, xyz in zip(OBJECTS, coords)}
    layout = dict(scene=9000, permutation="120", target_slot=2, poses=poses)
    g = dict(**key(mode, 0, 9000), scene_seed=9000, train_seed=0, group="T1",
             checkpoint_sha256="a"*64, revision="fixture", layout=layout)
    runner = Runner(Client(0), pack, g)
    gate = Episode(folder, runner)
    rec = TimedRecorder(folder, runner)
    gate.enter(9000, runner)
    gate.check_initialization(9000)
    runner.reset()
    rec.started = True
    rec.raw = RawWriter(folder)
    rec.journal = (folder / "events.jsonl").open("xb")
    limits = [[-2, 2]]*7
    arm = dict(arm_position_limits=limits, arm_joint_names=JOINTS[:7], state_names=JOINTS,
               observations="pre-action", arm_scale=[1]*7, arm_offset=[0]*7)
    gripper = {"joint_names": JOINTS[7:], "closed": [0., 0.], "open": [.04, .04]}
    align = dict(matching_control_and_camera_episodes=80)
    rec.info.update(initial=initial, reset=initial, shapes=SHAPES, dt=.05, physics_dt=.01,
                    decimation=5, first_counter=7, arm_limits=limits, score={}, alignment=align,
                    scene_keys=SCENE_KEYS, joint_names=JOINTS, object_names=OBJECTS[:3],
                    filters=OBJECTS[:3], quaternion="wxyz", destination="bowl",
                    contract=dict(joint_action=arm, gripper_action=gripper))
    publish(folder / "reset.json", rec.info)
    for i in range(steps+1):
        rec.raw.append(i, 7+i, {name: np.full(shape, i, np.uint8) for name, shape in SHAPES.items()})
        row = dict(**initial, sim_step=7+i)
        if i:
            row.update(arm_processed=action[0, :7].numpy(), finger_processed=np.full(2, .02, "f"))
        rec.states.append(row)
        if i < steps:
            action = runner.select_action(observation(i))
            rec.command(action, action, action)
            rec.goals.append(dict(success=False))
            runner.requests[-1]["executed"] += 1
    rec.terminal = True
    rec.close()
    assert not rec.gaps
    write_plans(folder, runner.plans)
    clipping = dict(clipped_steps=0, arm_steps=0, gripper_steps=0)
    row = dict(seed=9000, success=False, terminated=True, truncated=False, steps=steps,
               reason="environment termination", status="completed", goal_status=rec.goals[-1],
               recording_alignment=align, elapsed_seconds=1., action_clipping=clipping,
               perturbation=dict(enabled=False))
    report = dict(score_complete=True, status="completed", successes=0, episodes_completed=1,
                  episodes_requested=1, control_hz=20, replan_hz=5, replan_every_steps=4,
                  suite="tac_recog", task_id=7, backend="gsmini", seeds=[9000], seed_start=9000,
                  max_steps=552, score_type="nominal", scene_reset="fresh_per_seed", train_seed=0,
                  model=mode, revision=g["revision"], checkpoint_sha256=g["checkpoint_sha256"],
                  episodes=[row], success_contract={})
    publish(folder / "results.json", report)
    result = seal(folder, g, [gap] if gap else [], timing={}, began=began, previous=previous)
    assert result["official_valid"] and result["archive_complete"] == (not gap), result["gaps"]
    return folder


def test_complete_archive_video_and_verified_zip(tmp_path):
    from adaptive_tac_score import compress, render, score

    folder = fixture_archive(tmp_path)
    result = score(folder)
    assert not result["episode"]["success"]
    assert result["episode"]["no_clear_selection"] == 1
    assert result["episode"]["placement_den"] == 0
    assert result["episode"]["placement"] is None
    assert result["checks"]["frames"] == 6
    assert result["checks"]["verified_input_packets"] == 2
    clocks = result["planning"]
    assert clocks["n"] == 2 and clocks["latency_ms"]["p95"] == 1.25
    assert clocks["synchronous"] and clocks["window_ms"] == 200
    for req in read(folder / "requests.json"):
        assert req["pack_ms"] + req["client_ms"] == pytest.approx(req["roundtrip_ms"])
    assert result["checks"]["unique_frames"] == dict.fromkeys(SENSORS, 6)
    assert not any(result["checks"]["official_recheck_disagreements"].values())
    assert compress(folder, tmp_path / "episode.zip", result["receipt_sha256"])["verified"]
    assert render(tmp_path / "single.mp4", [(folder, result)])["decoded_frames"] == 6
    other = fixture_archive(tmp_path, "D", 3)
    both = [(folder, result), (other, score(other))]
    assert render(tmp_path / "pair.mp4", both)["decoded_frames"] == 6
    with pytest.raises(FileExistsError):
        render(tmp_path / "single.mp4", [(folder, result)])
    with (folder / "raw" / "agentview.rgb").open("r+b") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="changed scene file"):
        score(folder)


def test_official_failure_persists_after_archive_gap(tmp_path):
    folder = fixture_archive(tmp_path, gap="missing auxiliary trace")
    receipt = read(folder / "failed.json")
    assert receipt["official_valid"] and receipt["consumed"] and not receipt["success"]
    assert not (folder / "completed.json").exists()
    with pytest.raises(ValueError):
        output(job(tmp_path))


def test_issuing_request_is_not_the_contact_state():
    from adaptive_tac_score import attribution

    event = [dict(first_touch_tick=202)]
    metrics = dict(selection_request_t=40, first_fusion_read_t=44, tactile_path=1)
    assert attribution(metrics, event)["selection_timing"] == "issued_before_first_touch"
    metrics["selection_request_t"] = 44
    assert attribution(metrics, event)["selection_after_read"] == 1
    metrics.update(first_fusion_read_t=None, tactile_path=0)
    assert attribution(metrics, event)["selection_timing"] == "vision_only_after_touch"
    metrics.update(selection_request_t=None)
    assert attribution(metrics, event)["selection_timing"] == "no_clear_selection"


def test_pair_distinguishes_quaternion_sign_pixel_drift_and_robot_motion(tmp_path):
    from copy import deepcopy

    from adaptive_tac_score import compare_pair, score

    a = score(fixture_archive(tmp_path))
    b = score(fixture_archive(tmp_path, "D"))
    for field in ("reset", "initial"):
        b[field]["objects"][2][3] *= -1
    b["first"]["raw"]["wristview"] = "changed"
    report = compare_pair(a, b)
    assert report["strict_pair"] and report["same_first_noise"]
    assert not report["same_raw"]["wristview"]
    c = deepcopy(b)
    c["initial"]["joints"][7] += 1e-9
    changed = compare_pair(a, c)
    assert changed["reset"]["equal_robot_and_task_poses"]
    assert not changed["strict_pair"]
    with pytest.raises(ValueError, match="same seed"):
        compare_pair(a, a)


def test_dispatch_copies_metadata_and_excludes_layout_from_runner(tmp_path, monkeypatch):
    import adaptive_tac_rollout as launch

    calls = []

    class Worker:
        def __init__(self, path):
            assert path == "fixture.sock"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls.append("close")

        def reset(self, task, mode, seed, scene):
            calls.append((task, mode, seed, scene))
            return dict(**key(mode, seed, scene), revision="r", checkpoint_sha256="b"*64)

    monkeypatch.setitem(sys.modules, "adaptive_client", SimpleNamespace(Client=Worker))
    monkeypatch.setitem(sys.modules, "adaptive_sensors", SimpleNamespace(pack_history=pack))
    reg = dict(scenes=[dict(scene=9000, group="T1", poses={"secret": "archive only"})],
               schedules={"T1": dict(seeds=[9000])}, split_sha256="d"*64, source={})

    def inspect(app, root, gate, rec, meta, schedule):
        assert "layout" not in rec.runner.g and "layout" in rec.info
        assert meta["nested"]["x"] == 0
        meta["nested"]["x"] = 1
        raise InterruptedError("before physical entry")

    monkeypatch.setattr(launch, "evaluate_one", inspect)
    meta = dict(nested=dict(x=0))
    for mode in ("Full", "D"):
        item = job(tmp_path, mode)
        with pytest.raises(InterruptedError):
            launch.execute(item, None, tmp_path, "fixture.sock", reg, meta, {})
        assert not output(item).exists()
    assert calls == [(TASK, "Full", 0, 9000), "close", (TASK, "D", 0, 9000), "close"]
    assert meta["nested"]["x"] == 0
    with pytest.raises(ValueError, match="registry"):
        launch.execute(dict(item, scenes_sha256="0"*64), None, tmp_path, "fixture.sock", reg, meta, {})


def test_resident_reset_checks_are_passive_and_scoped_to_one_app(tmp_path):
    previous = {}
    first = fixture_archive(tmp_path, previous=previous)
    ref = read(first / "completed.json")["reset_audit"]
    assert ref["reference"] is ref["strict_match"] is None
    second = fixture_archive(tmp_path, "D", previous=previous)
    paired = read(second / "completed.json")["reset_audit"]
    assert paired["reference"]["mode"] == "Full" and paired["strict_match"]
    assert paired["same_first_counter"] and paired["same_first_noise"]
    assert all(paired["same_initial_forces"].values()) and all(paired["same_raw"].values())
    assert set(previous) == {9000} and "trajectory" not in previous[9000]
    previous[9000]["initial"]["joints"][0] += 1e-9
    previous[9000]["forces"]["gel_force_w"] = "changed"
    previous[9000]["raw"]["agentview"] = "changed"
    previous[9001] = dict(xy=previous[9000]["xy"] + .000099)
    previous[9002] = dict(xy=previous[9000]["xy"] + .000101)
    third = fixture_archive(tmp_path, "DPX", previous=previous)
    receipt = read(third / "completed.json")
    audit = receipt["reset_audit"]
    assert receipt["official_valid"] and not receipt["success"] and receipt["archive_complete"]
    assert audit["reference"]["mode"] == "Full" and not audit["strict_match"]
    assert audit["reset"]["equal_robot_and_task_poses"] and not audit["initial"]["equal_robot_and_task_poses"]
    assert not audit["same_initial_forces"]["gel_force_w"] and not audit["same_raw"]["agentview"]
    assert audit["measured_duplicate_of"] == [9001]
