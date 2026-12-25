"""A short synthetic archive exercises native score preservation and causal verification."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_rollout_archive as arc
import recog07_freeze_rollout_io as io
from train_tacmind import noise


def fixture(folder, window="R4", success=True):
    g = dict(window=window, mode="vision", train_seed=0, scene_seed=9004, git="1"*40, grant_id="a"*32,
             task=arc.TASK, policy_sha256="b"*64, project=arc.PROJECT)
    d = folder / window / g["mode"] / "s0/scene_9004"
    d.mkdir(parents=True)
    t = 5
    a = {k: np.zeros((n, *shape), dtype="f")
         for n, group in ((t+1, arc.STATES), (t, arc.ACTIONS)) for k, shape in group.items()}
    a["time"] = np.arange(t+1) * .05
    a["sim_step"] = np.arange(t+1) + 5
    a["joints"][:, 0] = np.arange(t+1) / 100.
    a["success"] = np.array([False] * (t-1) + [success])
    a["predicted_chunks"] = np.zeros((2, 16, 8), dtype="f")
    a["finger_processed"][:] = .02
    a["predicted_chunks"][1, 1:] = 2
    np.savez(d / "trajectory.npz", **a)
    states = {k: a[k][0] for k in ("joints", "velocity", "robot_base", "ee", "objects", "destination")}
    limits = [[-1, 1]] * 7
    goals = [dict(success=bool(x)) for x in a["success"]]
    align = dict(matching_control_and_camera_episodes=80)
    score = dict(task_id=7)
    meta = dict(**g, reset=states, initial=states, arm_limits=limits, score=score, dt=.05, physics_dt=.01,
                decimation=5, destination="bowl", alignment=align, object_names=arc.OBJECTS,
                joint_names=arc.JOINTS, scene_keys=arc.SCENE_KEYS, quaternion="wxyz", units="m rad s N",
                shapes=io.SHAPES, first_counter=5, filters=["/World/" + k for k in arc.OBJECTS],
                contract=dict(joint_action=dict(arm_position_limits=limits, arm_scale=[.5]*7, arm_offset=[0]*7),
                              gripper_action=dict(closed=[0, 0], open=[.04, .04])))
    io.publish(d / "reset.json", meta)
    io.publish(d / "reset_entered.json", g)
    io.publish(d / "goals.json", goals)
    io.publish(d / "trace.json", dict(**meta, steps=t, terms=[] if success else ["object_out"],
                                      pre_reset=not success, goal=goals[-1]))
    episode = dict(seed=9004, status="completed", steps=t, success=success, terminated=not success,
                   reason="shared task success monitor" if success else "environment termination",
                   truncated=False, recording_alignment=align, goal_status=goals[-1],
                   action_clipping=dict(clipped_steps=0, arm_steps=0, gripper_steps=0),
                   perturbation=dict(enabled=False))
    report = dict(seeds=[9004], seed_start=9004, episodes_requested=1, episodes=[episode], successes=int(success),
                  score_complete=True, episodes_completed=1, status="completed", task_id=7, suite="tac_recog",
                  backend="gsmini", model=g["mode"], window=window, train_seed=0, checkpoint_sha256=g["policy_sha256"],
                  control_hz=20, replan_hz=5, replan_every_steps=4, scene_reset="fresh_per_seed", max_steps=552, score_type="nominal",
                  success_contract=score)
    io.publish(d / "results.json", report)
    writer = io.RawWriter(d)
    buf, requests = [], []
    for i in range(t+1):
        px = {k: np.full(shape, i*10 + j, dtype="u1") for j, (k, shape) in enumerate(io.SHAPES.items())}
        writer.append(i, i+5, px)
        buf.append(arc.preprocess(io.observation(a["joints"][i], px)))
        if i % 4 == 0 and i < t:
            p = arc.pack_history(buf, window)
            stats = dict(sha256="3"*64, nonzero=512, mean=.1, variance=.01, max_abs=2)
            requests.append(dict(**g, t=i, time_s=i*.05, executed=min(t-i,4), latency_ms=100.,
                                 rgb_indices=arc.frames(i, window), touch_indices=arc.history(i),
                                 input_sha256={k: io.sha_array(x) for k, x in p.items()},
                                 noise_sha256=io.sha_array(noise(0, arc.TASK, 9004, i).numpy()),
                                 prediction_sha256=io.sha_array(a["predicted_chunks"][i // 4]),
                                 tactile_stats=[stats, stats]))
    writer.close()
    io.publish(d / "frames.json", writer.index(9004, t))
    io.publish(d / "requests.json", requests)
    return d, g


@pytest.mark.parametrize("window,success", [("R4", True), ("L16", False)])
def test_complete_short_prefix_and_terminal_boundary(tmp_path, window, success):
    d, g = fixture(tmp_path, window, success)
    receipt = arc.seal(d, g, [])
    assert receipt["archive_complete"] and receipt["success"] == success
    result = arc.audit(d)
    assert (result["frames"], result["requests"], result["commands"]) == (6, 2, 5)
    with pytest.raises(ValueError):
        arc.seal(d, g, [])
    (d / "unexpected").touch()
    with pytest.raises(ValueError, match="coverage"):
        arc.audit(d)


@pytest.mark.parametrize("failure", ["pixels", "request", "prefix", "timing", "missing_official", "partial_official"])
def test_incomplete_archive_preserves_existing_verdict(tmp_path, failure):
    d, g = fixture(tmp_path)
    if failure == "pixels":
        (d / "raw/wristview.rgb").unlink()
    elif failure == "request":
        requests = arc.read(d / "requests.json")
        requests[0]["rgb_indices"][-1] = 1
        (d / "requests.json").write_bytes(io.encoded(requests))
    elif failure == "partial_official":
        report = arc.read(d / "results.json")
        report.update(score_complete=False, status="error")
        (d / "results.json").write_bytes(io.encoded(report))
    elif failure == "missing_official":
        (d / "results.json").unlink()
    else:
        with np.load(d / "trajectory.npz") as f:
            data = dict(f)
        if failure == "timing":
            data["sim_step"][-1] += 1
        else:
            data["predicted_chunks"][-1, 0, 0] = 1
        np.savez(d / "trajectory.npz", **data)
    receipt = arc.seal(d, g, [])
    assert receipt["official_valid"] == (not failure.endswith("_official"))
    assert receipt["success"] is (None if failure.endswith("_official") else True)
    assert not receipt["archive_complete"] and receipt["error"]
    assert (d / "failed.json").is_file() and not (d / "completed.json").exists()
