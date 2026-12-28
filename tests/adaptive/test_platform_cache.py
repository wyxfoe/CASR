"""CPU fixtures exercising actual partitioning, cache/replay writes and checks."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return (importlib.import_module("adaptive_fr3_cache_core"),
            importlib.import_module("adaptive_uni_cache"))


def test_univtac_alignment_and_calibration(modules):
    _, uni = modules
    q = np.arange(20 * 8, dtype="f").reshape(20, 8)
    q[:, 7] = np.linspace(-.01, .05, 20)
    state, targets = uni.windows(q)
    assert state.shape == (4, 8) and targets.shape == (4, 16, 8)
    assert state[0, 7] == 0 and targets[-1, -1, 7] > 1
    for i, x in enumerate(targets):
        np.testing.assert_array_equal(state[i, :7], q[i, :7])
        np.testing.assert_array_equal(x[:, :7], q[i+1:i+17, :7])
        np.testing.assert_array_equal(x[:, 7], q[i+1:i+17, 7]/.04)
    x = np.random.default_rng(0).integers(256, size=(6, 2, 28, 16), dtype=np.uint8)
    rest, scale = uni.calibration([x[:2], x[2:5]])
    train = x[:5].astype("f")/255
    np.testing.assert_array_equal(rest, train.mean(0, dtype="d").astype("f"))
    assert scale == float((train-rest).std())


def pack(history):
    state, rgb, pad = map(np.stack, zip(*history))
    t = len(history)-1
    return dict(state=state[-1], length=np.int64(t),
                rgb=rgb[np.maximum(t+np.r_[np.arange(-31, 0, 2), 0], 0)],
                touch=pad[np.maximum(t+np.arange(-31, 1), 0)])


class FixtureEncoder:
    def __init__(self, core):
        self.core = core
        self.identity = dict(sensors_sha256="fixture")

    def __call__(self, rgb, touch, length):
        x = dict(length=length)
        for k, v in (("current", rgb[:, -1]), ("past", rgb[:, -2]),
                     ("touch", touch[:, 0]), ("instant", touch[:, -1])):
            x[k] = np.broadcast_to(v[:, 0, 0, 0].reshape(-1, 1, 1) if v.ndim == 4 else
                                  v[:, 0, 0, 0, 0].reshape(-1, 1, 1),
                                  (len(v), *self.core.SHAPE[k])).astype("f2")
        return x


def test_univtac_cache_replay_and_forged_shard(modules, tmp_path, monkeypatch):
    core, uni = modules
    original_sha = core.sha
    monkeypatch.setattr(core, "sha", lambda f: "fixture" if Path(f).name == "adaptive_sensors.py"
                        else original_sha(f))
    engine = FixtureEncoder(core)
    parts, rows = [], []
    for episode, n, split in [(7, 1, "train"), (83, 17, "val")]:
        part = dict(episode=episode, n=n, lo=0, hi=n+16, first=0, stride=1, rank=len(parts), split=split)
        parts.append(part)
        state = np.full((n, 8), episode, "f")
        target = np.zeros((n, 16, 8), "f")
        rgb = np.broadcast_to(np.arange(n, dtype="u1")[:, None, None, None, None], (n, 2, 256, 256, 3))
        pads = np.full((n, 2, 28, 16), 37, "u1")
        data = core.materialize(part, state, target, uni.batches(state, rgb, pads, 3, pack, True), engine)
        replay = uni.replay_inputs(data, rgb, pads, engine) if episode == 83 else None
        rows.append((data, replay))
    np.testing.assert_array_equal(rows[1][1]["ids"], [[83, 0], [83, 8], [83, 16]])
    np.testing.assert_array_equal(rows[1][0]["past"][:, 0, 0], np.maximum(np.arange(17)-1, 0))
    nums = [core.array_sha(np.concatenate([data[k] for data, _ in rows])) for k in core.NUMERIC]
    frozen = dict(rest=torch.zeros(2, 28, 16), scale=1.)
    core.prepare(tmp_path, core.UNI, parts, dict(train=[7], val=[83]), frozen, {}, 2, nums)
    folder = tmp_path/core.UNI
    plan = core.load_plan(tmp_path, core.UNI)
    for rank in (1, 0):
        todo = list(core.pending(folder, plan, rank))
        assert todo == [(rank, parts[rank])]
        data, replay = rows[rank]
        core.finish(folder, plan, rank, data, engine, {}, replay)
        assert list(core.pending(folder, plan, rank)) == []
        if rank == 1:
            with pytest.raises(FileNotFoundError):
                core.reduce_task(tmp_path, core.UNI)
            assert not (folder/"complete.json").exists()
    manifest = core.reduce_task(tmp_path, core.UNI)
    assert [s["split"] for s in manifest["shards"]] == ["train", "val"]
    assert manifest == core.reduce_task(tmp_path, core.UNI, verify=True)
    with pytest.raises(ValueError):
        list(core.pending(folder, plan, 0))
    with (folder/"part0001.npz").open("ab") as out:
        out.write(b"bad")
    with pytest.raises(ValueError, match="receipt"):
        core.reduce_task(tmp_path, core.UNI, verify=True)
