"""CPU contract fixtures. No simulator, training, socket or renderer."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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
