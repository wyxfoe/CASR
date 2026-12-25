"""CPU-only event fixtures for the single-scene entry. No TacMind or Isaac imports."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_rollout as launch
import recog07_freeze_rollout_archive as arc
import recog07_freeze_rollout_io as io
import recog07_freeze_rollout_observer as tap
import recog07_freeze_worker_service as bridge
from train_tacmind import noise


def fixture(tmp_path, monkeypatch, scene=9004):
    g = dict(window="L16", mode="parallel", train_seed=0, scene_seed=scene, git="1"*40,
             grant_id="5"*32, task=arc.TASK, policy_sha256="a"*64, project=arc.PROJECT,
             gpu="fixture", host="fixture")
    a = NS(run=tmp_path / arc.PROJECT, window=g["window"], mode=g["mode"], scene=scene,
           grant=tmp_path / "fixture.json")
    a.run.mkdir()
    runner = bridge.Runner(None, g, dict(**arc.identity(g), pid=9, deploy_sha256="b"*64))
    gate = launch.Gate(a, g)
    calls = []
    monkeypatch.setenv("CASR_GRANT_SHA256", "e"*64)

    def consume(path, root, w, m, *, scene, policy_sha256):
        assert (path, root, w, m, scene, policy_sha256) == (a.grant, a.run, a.window, a.mode,
                                                         a.scene, g["policy_sha256"])
        assert not gate.folder.exists()
        calls.append(scene)
        p = bridge.start_path(root, g)
        p.parent.mkdir(parents=True)
        io.publish(p, dict(**g, pid=os.getpid(), grant_sha256=os.environ["CASR_GRANT_SHA256"]))
        return g

    monkeypatch.setattr(launch.dispatch, "consume", consume)
    monkeypatch.setattr(launch, "service", lambda args, grant: nullcontext(runner))
    return gate, runner, calls


@pytest.mark.parametrize("scene", launch.SCENES)
def test_single_entry_before_any_initialization(tmp_path, monkeypatch, scene):
    gate, runner, calls = fixture(tmp_path, monkeypatch, scene)
    assert not gate.folder.exists() and not calls
    with pytest.raises(ValueError):
        gate.check_initialization(scene)
    with pytest.raises(ValueError):
        gate.enter(9005, runner)
    assert not calls and not gate.folder.exists()
    gate.enter(scene, runner)
    marker = bridge.start_path(gate.a.run, gate.grant)
    entry = arc.read(gate.folder / "reset_entered.json")
    assert entry["start_sha256"] == bridge.checksum(marker)
    assert arc.identity(entry) == runner.g and runner.consumed
    gate.check_initialization(scene)
    for fn in (lambda: gate.enter(scene, runner), lambda: gate.check_initialization(scene),
               lambda: launch.Gate(gate.a, gate.grant)):
        with pytest.raises(ValueError):
            fn()
    assert calls == [scene]
    with pytest.raises(ValueError):
        bridge.started(gate.a.run, gate.grant, -1)


def test_pre_entry_abort_and_post_entry_interrupt(tmp_path, monkeypatch):
    gate, runner, calls = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(launch, "trial", lambda *args: (_ for _ in ()).throw(RuntimeError("early")))
    with pytest.raises(RuntimeError, match="early"):
        launch.execute(None, gate, {}, {})
    assert not calls and not gate.folder.exists()

    def interrupt(app, gate, runner, rec, meta, schedule):
        gate.enter(gate.a.scene, runner)
        raise InterruptedError("post entry")

    monkeypatch.setattr(launch, "trial", interrupt)
    with pytest.raises(InterruptedError):
        launch.execute(None, gate, {}, {})
    failed = arc.read(gate.folder / "failed.json")
    assert calls == [9004] and failed["consumed"] and not failed["official_valid"]
    assert failed["success"] is None and "post entry" in failed["error"]


def test_nominal_singleton_and_reject_session_cli(tmp_path, monkeypatch):
    gate, runner, calls = fixture(tmp_path, monkeypatch)
    schedule = dict(seeds=list(launch.SCENES), max_steps=552, seed_start=9000)
    opts, run = launch.settings(gate.a, gate, runner, {}, schedule, NS(enabled=False))
    assert opts.seeds == [9004] and opts.seed_start == 9004 and opts.max_steps == 552
    assert len(schedule["seeds"]) == 5 and opts.output_dir == gate.folder
    p, report = run.policy(None, None)
    assert p is runner and report["window"] == "L16" and report["replan_every_steps"] == 4
    with pytest.raises(ValueError):
        launch.settings(gate.a, gate, runner, {}, schedule, NS(enabled=True))
    argv = ["fixture", "--run", str(gate.a.run), "--mode", "parallel", "--window", "L16",
            "--scene", "9004", "--grant", str(gate.a.grant)]
    for extra in (["--session"], ["--scene-list", "9001"], ["--look", "full"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            bridge.arguments()
    assert not calls


def state_fixture():
    zeros = torch.zeros
    body = NS(root_pos_w=zeros(1, 3), root_quat_w=torch.tensor([[1., 0, 0, 0]]), root_vel_w=zeros(1, 6))
    robot = NS(**vars(body), joint_pos=zeros(1, 9), joint_vel=zeros(1, 9))
    ee = NS(target_pos_w=zeros(1, 1, 3), target_quat_w=body.root_quat_w[:, None])
    scene = {k: NS(data=body) for k in (*arc.SCENE_KEYS, "bowl")}
    scene.update(robot=NS(data=robot), ee_frame=NS(data=ee))
    for i, side in enumerate(("left", "right")):
        for j, part in enumerate(("contact", "case_contact")):
            values = torch.arange(5, dtype=torch.float32) + 10*i + 100*j
            force = values.view(1, 5, 1, 1, 1).expand(1, 5, 1, 3, 3)
            scene[f"gsmini_{side}_{part}"] = NS(data=NS(force_matrix_w_history=force,
                                                          net_forces_w_history=force[:, :, :, 0]))
    arm = NS(processed_actions=zeros(1, 7), position_limits=torch.tensor([[[-1., 1.]]*7]))
    terms = dict(arm_action=arm, gripper_action=NS(processed_actions=torch.full((1, 2), .02)))
    return NS(scene=scene, common_step_counter=8, action_manager=NS(get_term=terms.__getitem__),
              _reset_idx=lambda ids: robot.joint_pos.fill_(-1),
              termination_manager=NS(active_terms=["stop"], _term_dones=torch.tensor([[True]])))


def images(env, last=False):
    return {k: np.full(shape, env.common_step_counter + j, dtype="u1")
            for j, (k, shape) in enumerate(io.SHAPES.items())}


def metadata(env, task, meta):
    return dict(score=dict(task_id=7), dt=.05, physics_dt=.01, decimation=5, destination="bowl",
                alignment=dict(matching_control_and_camera_episodes=80), object_names=arc.OBJECTS,
                joint_names=arc.JOINTS, scene_keys=arc.SCENE_KEYS, quaternion="wxyz", units="m rad s N",
                shapes=io.SHAPES, filters=["/World/" + k for k in arc.OBJECTS],
                contract=dict(joint_action=dict(arm_position_limits=[[-1, 1]]*7, arm_scale=[1]*7,
                                                arm_offset=[0]*7),
                              gripper_action=dict(closed=[0, 0], open=[.04, .04])))


def inject_events(app, gate, runner, rec, meta, schedule):
    """Emit fixed synthetic arrays into the hooks. No dynamics or official evaluation."""
    env = state_fixture()
    module = NS(initialize_task_environment=lambda *a, **kw: None)
    reporting = NS(write_json=io.publish)
    g = gate.g
    seed = g["scene_seed"]

    class Session:
        @contextmanager
        def episode(self, seed):
            assert gate.consumed and (gate.folder / "reset_entered.json").is_file()
            module.initialize_task_environment(None, env, seed, task={})
            yield env, torch.zeros(1, 8)

        def start_monitor(self, env, limit):
            return limit

    goals = [dict(success=False), dict(success=meta["success"])]
    interface = NS(PolicyEvaluationSession=Session, set_policy_action=lambda target, action, arm: target,
                   policy_goal_after_step=lambda env, monitor, **kwargs: goals[monitor])
    original = Session.episode
    session = Session()
    with tap.watch(gate, rec, meta, interface, module, reporting):
        with session.episode(seed) as (e, action):
            runner.reset()
            session.start_monitor(e, 552)
            packet = arc.pack_history([arc.preprocess(io.observation(np.zeros(9, dtype="f"), images(e)))],
                                      g["window"])
            y = np.zeros((16, 8), dtype="f")
            y[2:] = 5
            stats = dict(mean=.1, variance=.1, max_abs=1., sha256="1"*64, nonzero=512)
            runner.requests.append(dict(**g, t=0, rgb_indices=arc.frames(0, g["window"]),
                                        touch_indices=arc.history(0), time_s=0., latency_ms=1.,
                                        executed=0, prediction_sha256=io.sha_array(y),
                                        input_sha256=bridge.inputs(packet), tactile_stats=[stats]*2,
                                        noise_sha256=io.sha_array(noise(0, arc.TASK, seed, 0).numpy())))
            runner.chunks.append(y)
            for i in range(2):
                runner.step += 1
                interface.set_policy_action(torch.zeros(1, 8), action, None)
                e.common_step_counter += 1
                e.scene["robot"].data.joint_pos[0, 0] = i + 1
                if i == 1 and not meta["success"]:
                    e._reset_idx([0])
                assert interface.policy_goal_after_step(e, i, extra_environment=False) == goals[i]
            assert runner.finished
        episode = dict(seed=seed, steps=2, status="completed", success=meta["success"],
                       terminated=not meta["success"], truncated=False, perturbation=dict(enabled=False),
                       reason="shared task success monitor" if meta["success"] else "environment termination",
                       action_clipping=dict(clipped_steps=0, arm_steps=0, gripper_steps=0),
                       recording_alignment=rec.info["alignment"], goal_status=goals[-1])
        report = dict(seeds=[seed], seed_start=seed, episodes_requested=1, episodes_completed=1,
                      episodes=[episode], successes=int(meta["success"]), score_complete=True, status="completed",
                      task_id=7, suite="tac_recog", backend="gsmini", model=g["mode"], window=g["window"],
                      train_seed=0, checkpoint_sha256=g["policy_sha256"], control_hz=20, replan_hz=5,
                      replan_every_steps=4, scene_reset="fresh_per_seed", max_steps=552, score_type="nominal",
                      success_contract=rec.info["score"])
        reporting.write_json(gate.folder / "results.json", report)
    assert Session.episode is original


@pytest.mark.parametrize("success,fault", [(False, False), (True, False), (True, True)])
def test_passive_evidence_before_auto_clear_and_terminal_receipt(tmp_path, monkeypatch, success, fault):
    gate, runner, calls = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(launch, "trial", inject_events)
    monkeypatch.setattr(tap, "metadata", metadata)
    monkeypatch.setattr(tap, "images", images)
    if fault:
        monkeypatch.setattr(io.RawWriter, "append", lambda *a: (_ for _ in ()).throw(OSError("write")))
        with pytest.raises(ValueError, match="incomplete"):
            launch.execute(None, gate, dict(success=success), {})
        row = arc.read(gate.folder / "failed.json")
        assert row["success"] is True and row["official_valid"] and not row["archive_complete"]
    else:
        launch.execute(None, gate, dict(success=success), {})
        assert arc.audit(gate.folder)["success"] is success
    assert calls == [9004] and runner.requests[0]["executed"] == 2
    with np.load(gate.folder / "trajectory.npz") as data:
        np.testing.assert_array_equal(data["joints"][:, 0], [0, 1, 2])
        np.testing.assert_array_equal(data["case_force_w"][1, :, 1, 0, 0], [114, 113, 112, 111, 110])
    events = [json.loads(x) for x in (gate.folder / "events.jsonl").read_bytes().splitlines()]
    assert [e["t"] for e in events if e["kind"] == "boundary"] == [0, 1, 2]
    assert events[-2]["pre_reset"] is (not success)
