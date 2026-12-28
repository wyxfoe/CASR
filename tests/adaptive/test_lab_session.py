"""CPU fixtures for the native API boundary. These rows have no physics engine."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import adaptive_lab_sim as sim
from adaptive_lab_archive import TASK, publish
from test_lab_archive import fixture_pack


class FixtureClient:
    def __init__(self):
        self.calls = []

    def reset(self, task, mode, seed, scene):
        self.mode = mode
        return dict(task=task, mode=mode, seed=seed, scene=scene,
                    checkpoint_sha256="a"*64, revision="b"*40)

    def plan(self, t, packed):
        self.calls.append(t)
        assert set(packed) == {"state", "rgb", "touch", "length"}
        assert packed["length"] == min(31, t)
        assert packed["state"][7] == np.float32(np.float32(.007)/.04)
        y = np.zeros((16, 8), "f")
        y[:, 0] = np.arange(t+1, t+17) / 1000.
        y[:, 7] = .007
        gates = np.full((20, 16, 3), .5, "f")
        if self.mode in ("V", "D"):
            gates[..., 1] = -1
        if self.mode in ("V", "NF"):
            gates[..., 0] = -1
        return dict(target=y, noise=np.full_like(y, t), gates=gates, latency_ms=80.)


class BoundaryRecords:
    """A caller can consume only the next prescribed row, with its exact command."""
    def __init__(self, success_at=17):
        import torch
        self.success_at = success_at
        self.device, self.cfg = "cpu", SimpleNamespace(step_lim=300)
        self.choice, self.plan_success = "rough", True
        self.take_action_cnt, self._physics_step_count, self.eval_success = 0, 240, False
        self.resets = 0
        self.q = torch.tensor([0.]*7 + [.007, .008])
        self._camera_manager = SimpleNamespace(cameras={k: SimpleNamespace(
            frame=torch.tensor([7]), _timestamp_last_update=torch.tensor([2.]))
            for k in sim.CAMERAS})
        self.pose = torch.tensor([.35, 0., .06, 1., 0., 0., 0.])
        self.orange = torch.tensor([.4, -.08, .002, 1., 0., 0., 0.])
        self.green = torch.tensor([.4, .08, .002, 1., 0., 0., 0.])
        self.frame = torch.zeros((270, 480, 3), dtype=torch.uint8)
        self.touch = torch.ones((240, 320, 3), dtype=torch.uint8) * 32
        target = torch.zeros(1, 9)
        robot = SimpleNamespace(
            data=SimpleNamespace(joint_pos_target=target, joint_vel=target*0,
                                 joint_stiffness=torch.tensor([[1250000.]*7+[2000.]*2]),
                                 joint_damping=torch.tensor([[2500.]*7+[100.]*2])),
            _joint_pos_target_sim=target,
            root_physx_view=SimpleNamespace(get_dof_position_targets=lambda: target,
                                             get_dof_velocity_targets=lambda: target*0),
            joint_names=[f"panda_joint{i}" for i in range(1, 8)] +
                        ["panda_finger_joint1", "panda_finger_joint2"])
        self._robot_manager = SimpleNamespace(robot=robot, _all_ids=torch.arange(9))

    def reset(self, seed, instructions):
        assert seed == 8801 and instructions == ["fixture"] and self.mode == "eval"
        self.resets += 1

    def _get_observations(self):
        i = self.take_action_cnt
        self._last_render_physics_step = self._physics_step_count
        for camera in self._camera_manager.cameras.values():
            camera.frame[0] = 7+i
            camera._timestamp_last_update[0] = 2+i/60
        self.frame[:, :, 0] = 60+(i*4)%180
        self.frame[:, :, 1] = 96
        item = self.pose.clone()
        if self.eval_success:
            item[:3] = self.orange[:3]
            item[2] += .015
        return dict(step=240+i, observation={k: dict(rgb=self.frame) for k in sim.CAMERAS},
                    tactile={k: dict(rgb_marker=self.touch, press_depth=self.q[7:]) for k in sim.TACTILE},
                    embodiment=dict(joint=self.q, ee=self.pose),
                    actor=dict(rough_prism=item, orange_pad=self.orange, green_pad=self.green))

    def take_action(self, action, action_type, force):
        assert action_type == "qpos" and force is False and self.resets == 1
        i = self.take_action_cnt + 1
        assert np.isclose(action[0].item(), i / 1000)
        assert np.isclose(action[7].item(), .007)
        self.q[0] = i / 1000
        self.q[8] = .007
        self._robot_manager.robot.data.joint_pos_target[0] = self.q
        self.take_action_cnt, self._physics_step_count, self.eval_success = i, 240+2*i, i == self.success_at
        return True, self.eval_success

    def check_success(self):
        return self.eval_success

    def check_early_stop(self):
        return False

    def clean_cache(self, result):
        assert result == ("success" if self.eval_success else "failed")
        self.cfg.save_dir.mkdir()
        n = self.take_action_cnt
        publish(self.cfg.save_dir / "metadata.json", {"8801": dict(
            result=result, cost_physics_step=240+2*n, cost_step=240+n)})


def fixture_job(folder):
    return dict(task=TASK, mode="Full", seed=0, scene=8801, out=str(folder))


def run_fixture(folder, task, client, mode="Full"):
    import torch

    def execute(path, peer, service):
        return sim.trial(sim.Observer(task), path, peer, ["fixture"], service, fixture_pack, torch.as_tensor)

    return sim.dispatch(dict(fixture_job(folder), mode=mode), {}, lambda: nullcontext(client), execute)


def test_prefix_partial_chunk_and_controller(tmp_path):
    task, client = BoundaryRecords(), FixtureClient()
    folder = tmp_path / "8801"
    done = run_fixture(folder, task, client)
    assert task.resets == 1 and client.calls == [0, 8, 16]
    assert done["success"] and done["steps"] == 17
    with np.load(folder / "trajectory.npz") as z, np.load(folder / "controller.npz") as c:
        np.testing.assert_array_equal(c["adopted"][1:, :8], z["target"])
        np.testing.assert_array_equal(z["length"], [0, 8, 16])
        np.testing.assert_array_equal(z["q"][1:, :8], z["target"])
        assert z["gates"].shape == (3, 20, 16, 3)
        assert z["time"].shape == (18,)
    with pytest.raises(FileExistsError):
        run_fixture(folder, task, client)
    assert task.resets == 1


def test_record_outcome_even_if_final_image_is_lost(tmp_path, monkeypatch):
    task = BoundaryRecords()
    snapshot = sim.snapshot

    def fail_last(task, archive, t):
        if t == 17:
            raise OSError("fixture missing frame")
        return snapshot(task, archive, t)

    monkeypatch.setattr(sim, "snapshot", fail_last)
    folder = tmp_path / "8801"
    with pytest.raises(OSError):
        run_fixture(folder, task, FixtureClient())
    assert sim.read(folder / "official.json")["steps"] == 17
    assert sim.read(folder / "infrastructure.json")["official"] is True
    assert not (folder / "completed.json").exists()


def test_bad_identity_prevents_reset(tmp_path):
    folder = tmp_path / "8801"
    job = dict(fixture_job(folder), revision="wrong")
    with pytest.raises(ValueError, match="disagree"):
        sim.dispatch(job, {}, lambda: nullcontext(FixtureClient()), lambda *_: pytest.fail("reset"))
    assert not sim.read(folder / "infrastructure.json")["official"]


def test_stop_and_reject_duplicate(tmp_path, monkeypatch):
    job = fixture_job(tmp_path / "8801")
    active, ready, done = (tmp_path / (name + ".json") for name in ("active", "ready", "done"))
    calls = []

    def dispatch(spec):
        calls.append(spec)
        assert active.is_file() and not ready.exists()
        folder = Path(spec["out"])
        folder.mkdir()
        publish(folder / "completed.json", {"success": False})
        return {"success": False}

    def next_job(_):
        assert json.loads(done.read_text())["success"] is False and not active.exists()
        done.unlink()
        publish(ready, dict(job, out=str(tmp_path / "second")))

    publish(ready, job)
    monkeypatch.setattr(sim.time, "sleep", next_job)
    with pytest.raises(ValueError, match="duplicate"):
        sim.consume(tmp_path, dispatch)
    assert calls == [job] and active.exists()
    with pytest.raises(ValueError, match="unreconciled"):
        sim.consume(tmp_path, dispatch)
    active.unlink()
    (tmp_path / "STOP").touch()
    sim.consume(tmp_path, dispatch)
    assert calls == [job]


def test_timeout_at_limit(tmp_path):
    task = SimpleNamespace(eval_success=False, check_early_stop=lambda: False, _physics_step_count=840)
    assert sim.terminal(task, 299, {}, tmp_path) is None
    assert sim.terminal(task, 300, {}, tmp_path)["reason"] == "step_limit"


def test_stopped_or_unreconciled_queue_never_boots_kit(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sim, "official", lambda _: {})
    monkeypatch.setattr(sim, "clock_sources", lambda _: {})
    monkeypatch.setattr(sys, "argv", ["lab", "--socket", "unused", "--queue", str(tmp_path)])
    (tmp_path / "STOP").touch()
    sim.main()
    (tmp_path / "active.json").touch()
    with pytest.raises(ValueError, match="unreconciled"):
        sim.main()
