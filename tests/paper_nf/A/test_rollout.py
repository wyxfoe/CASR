"""In-memory ACT replies and synthetic files only. No simulator, worker process or GPU."""
import numpy as np
import pytest
import torch

from adaptive_tac_archive import write_plans
from adaptive_tac_scenes import OBJECTS
from paper_nf.A import rollout
from paper_nf.A.archive import WEIGHTS, extract, seal
from paper_nf.A.contract import COMPLETED, SHAPES, SPLIT, key
from recog07_freeze_rollout_archive import JOINTS, SCENE_KEYS, STATES
from recog07_freeze_rollout_io import RawWriter, publish
from tacmind_rollout import checksum, read


def test_only_controller_claims(tmp_path):
    records = [dict(seed=i, checkpoint_sha256=h) for i, h in enumerate(WEIGHTS)]
    path = tmp_path / "rollout/recog07/act_tactile_s1/9000"
    job = dict(out=str(path), seed=1, scene=9000, checkpoint_sha256=WEIGHTS[1])
    publish(tmp_path / "ready.json", job)

    def accepted(out, ids, digest):
        assert path == out and ids["train_seed"] == 1 and ids["group"] == "T1"
        assert digest == checksum(tmp_path / "active.json")
        (tmp_path / "STOP").touch()
        return dict(archive_complete=True, official_valid=True, success=False)

    rollout.queue(tmp_path, records, "a"*40, accepted)
    done = read(tmp_path / "done.json")
    assert done["ok"] and not done["success"] and not (tmp_path / "active.json").exists()
    (tmp_path / "STOP").unlink()
    (tmp_path / "done.json").unlink()
    publish(tmp_path / "ready.json", dict(job, seed=0))
    with pytest.raises(ValueError, match="official terminal"):
        rollout.queue(tmp_path, records, "a"*40, accepted)
    assert not read(tmp_path / "done.json")["ok"]
    with pytest.raises(ValueError, match="stale"):
        rollout.queue(tmp_path, records, "a"*40, accepted)


def make_files(path, monkeypatch):
    ids = dict(key(1, 9100), scene_seed=9100, train_seed=1, revision="b"*40, checkpoint_sha256=WEIGHTS[1],
               completed_sha256=COMPLETED[1], normalization_sha256="1"*64, config_hash="2"*64,
               split_sha256=SPLIT)
    packets = []
    monkeypatch.setattr(rollout, "send", lambda sock, **data: packets.append(data))
    monkeypatch.setattr(rollout, "receive", lambda sock: dict(target=np.zeros((16, 8), "f"), latency_ms=0))
    runner = rollout.Runner(None, ids)
    gate = rollout.Episode(path, runner)
    gate.enter(9100, runner)
    runner.reset()
    with pytest.raises(ValueError):
        gate.enter(9100, runner)
    rec = rollout.Recorder(path, runner)
    rec.raw = RawWriter(path)
    state = {k: np.zeros(s, "f") for k, s in STATES.items() if k not in ("time", "sim_step")}
    for k in ("robot_base", "ee", "objects", "destination"):
        state[k][..., 3] = 1
    state["objects"][:, 0] = [.15, .10, .05]
    state["destination"][1] = -.2
    xy = np.vstack([state["objects"], state["destination"]])[:, :3]
    ids["layout"] = dict(scene=9100, target_slot=1, permutation="012",
                         poses={k: dict(position=v.tolist()) for k, v in zip(OBJECTS, xy)})
    limits = [[-2, 2]]*7
    arm = dict(arm_position_limits=limits, arm_joint_names=JOINTS[:7], state_names=JOINTS,
               observations="pre-action", arm_scale=[1]*7, arm_offset=[0]*7)
    gripper = dict(joint_names=JOINTS[7:], closed=[0., 0.], open=[.04, .04])
    align = dict(matching_control_and_camera_episodes=80)
    rec.info.update(initial=state, reset=state, shapes=SHAPES, dt=.05, physics_dt=.01, decimation=5,
                    first_counter=7, arm_limits=limits, score={}, alignment=align, scene_keys=SCENE_KEYS,
                    joint_names=JOINTS, object_names=OBJECTS[:3], filters=OBJECTS[:3], quaternion="wxyz",
                    destination="bowl", contract=dict(joint_action=arm, gripper_action=gripper))
    publish(path / "reset.json", rec.info)
    for t in range(6):
        pixels = {k: np.full(shape, t+i, np.uint8) for i, (k, shape) in enumerate(SHAPES.items())}
        rec.raw.append(t, t+7, pixels)
        sample = dict(state, sim_step=t+7)
        if t:
            sample.update(arm_processed=np.zeros(7, "f"), finger_processed=np.full(2, .02, "f"))
        rec.states.append(sample)
        if t < 5:
            obs = {"observation.images."+k: torch.from_numpy(v) for k, v in pixels.items()}
            action = runner.select_action(dict(obs, **{"observation.state": torch.zeros(9)}))
            rec.command(action, action, action)
            runner.requests[-1]["executed"] += 1
            rec.goals.append(dict(success=False))
    assert [p["key"].tolist() for p in packets] == [[1, 9100, 0], [1, 9100, 4]]
    assert packets[1]["gsmini_right"][0, 0, 0] == 7
    rec.terminal = True
    rec.close()
    assert not rec.gaps
    write_plans(path, runner.plans)
    row = dict(seed=9100, steps=5, status="completed", success=False, terminated=True, truncated=False,
               goal_status=rec.goals[-1], reason="environment termination", recording_alignment=align,
               action_clipping=dict(clipped_steps=0, arm_steps=0, gripper_steps=0), perturbation=dict(enabled=False))
    report = dict(suite="tac_recog", task_id=7, backend="gsmini", seed_start=9100, seeds=[9100],
                  score_complete=True, status="completed", successes=0, episodes_completed=1, episodes_requested=1,
                  max_steps=552, control_hz=20, replan_hz=5, replan_every_steps=4, score_type="nominal",
                  scene_reset="fresh_per_seed", train_seed=1, model="act_tactile", revision=ids["revision"],
                  checkpoint_sha256=WEIGHTS[1], episodes=[row], success_contract={})
    publish(path / "results.json", report)
    return ids


def test_terminal_and_video(tmp_path, monkeypatch):
    path, out = tmp_path / "episode", tmp_path / "media"
    ids = make_files(path, monkeypatch)
    result = seal(path, ids, [])
    assert result["archive_complete"] and not result["success"], result["gaps"]
    extract(path, out)
    assert read(out / "video.json")["decoded_frames"] == 6
    assert read(out / "score.json")["checks"]["verified_input_packets"] == 2
    assert read(out / "READY")["video.mp4"] == checksum(out / "video.mp4")
    with (path / "raw/wristview.rgb").open("r+b") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="changed ACT evidence"):
        extract(path, tmp_path / "media2")


def test_missing_raw_does_not_erase_official_failure(tmp_path, monkeypatch):
    path = tmp_path / "scene"
    ids = make_files(path, monkeypatch)
    (path / "raw/gsmini_left.rgb").unlink()
    result = seal(path, ids, [])
    assert result["official_valid"] and not result["archive_complete"]
    assert result["success"] is False and result["steps"] == 5 and (path / "failed.json").exists()
