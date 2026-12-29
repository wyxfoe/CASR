"""CPU-only contracts for the four new U1 keys. No optimizer steps or hardware calls."""
import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from four_policy.uni_vt import train


@pytest.fixture(autouse=True)
def preserve_rng():
    original = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(original[0])
    np.random.set_state(original[1])
    torch.set_rng_state(original[2])


@pytest.mark.parametrize("method,seed", [("act", 0), ("diffusion", 0), ("act", True),
                                         ("act", 3), ("dp", 1), ("vision", 1), ("act_rgb", 2)])
def test_rejected_before_any_io(method, seed, tmp_path):
    with pytest.raises(ValueError, match="whitelist"):
        train.run(tmp_path, None, method, seed, "check")
    assert not list(tmp_path.iterdir())


def test_real_sampler_rebuild_and_separate_rng(monkeypatch):
    # Exercise native._order (one draw per step) and the initialization hash on the CPU.
    def fake_build(method, stats, training, device):
        assert training and device == "cpu"
        return torch.nn.Linear(8, 2 if method == "act" else 3)

    def manifest(net, bank, batch, validate, method, task, seed):
        cfg = dict(arm=method, seed=seed, stats={})
        return dict(policy=method, seed=seed, params=train.PARAMS[method], config=cfg)

    monkeypatch.setattr(train, "build", fake_build)
    monkeypatch.setattr(train.native, "_manifest", manifest)
    monkeypatch.setattr(train, "RECIPES", {m: train.digest(dict(arm=m, seed=0, stats={})) for m in train.ARMS})
    seen = {}
    for method in train.ARMS:
        for seed in (1, 2):
            _, order, g, meta = train.fresh({"stats": {}}, method, seed, "cpu")
            assert meta["seed"] == seed and g.initial_seed() == meta["sampler_seed"] == 1000 + seed
            assert torch.initial_seed() == seed
            assert random.random() == random.Random(seed).random()
            assert np.random.random() == np.random.RandomState(seed).random_sample()
            expected = torch.randint(515, (128,), generator=torch.Generator().manual_seed(seed+1000))
            assert torch.equal(order[0], expected)
            torch.rand(123)
            np.random.rand(17)
            random.random()
            _, repeat, restored, rebuilt = train.fresh({"stats": {}}, method, seed, "cpu")
            assert meta == rebuilt and torch.equal(order, repeat) and torch.equal(g.get_state(), restored.get_state())
            seen[method, seed] = meta
    for seed in (1, 2):
        assert seen["act", seed]["order_sha256"] == seen["diffusion", seed]["order_sha256"]
    for method in train.ARMS:
        for field in ("initialization_sha256", "order_sha256"):
            assert seen[method, 1][field] != seen[method, 2][field]


def test_preflight_rejects_relabelled_first_batch_and_broken_finger():
    order = torch.tensor([[12, 34]])
    meta = dict(seed=1, policy="act", uuid="one")
    ev = dict(updates=0, batch=train.BATCH, first_batch_sha256=train.order_sha(order[0]),
              streams={k: dict(input_var=1., feature_var=1., feature_grad_l2=1., param_grad_l2=1.)
                       for k in train.KEYS})
    proof = dict(manifest=dict(meta, uuid="another"), evidence=ev)
    train.check_proof(proof, meta, order)
    with pytest.raises(ValueError):
        train.check_proof(proof, dict(meta, seed=2), order)
    with pytest.raises(ValueError):
        train.check_proof(proof, meta, order.flip(1))
    with pytest.raises(ValueError):
        train.check_proof(dict(proof, evidence=dict(ev, updates=1)), meta, order)
    for finger in train.KEYS[-2:]:
        altered = copy.deepcopy(proof)
        altered["evidence"]["streams"][finger]["feature_grad_l2"] = 0
        with pytest.raises(ValueError):
            train.check_proof(altered, meta, order)


@pytest.mark.parametrize("method", train.ARMS)
def test_atomic_resume_rng_and_digest(tmp_path, method, monkeypatch):
    # Stand in for the global CUDA generator without touching a CUDA runtime.
    stream = torch.Generator().manual_seed(432)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: stream.get_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: stream.set_state(state))
    sampler = torch.Generator().manual_seed(1001)
    n = train.INTERVAL
    meta = dict(policy=method, seed=1)
    dp = method == "diffusion"
    payload = dict(step=n, cursor=n, losses=torch.ones(n), manifest=train.digest(meta),
                   rng=train.rng_state(sampler), opt={"state": {"step": torch.tensor(n)}},
                   scheduler=dict(last_epoch=n) if dp else None, ema=dict(weights=torch.zeros(3)) if dp else None)
    train.save_checkpoint(tmp_path, n, payload)
    (tmp_path / "interrupted.tmp").write_bytes(b"truncated")
    restored = train.load_checkpoint(tmp_path, meta, sampler)

    def draw():
        return (random.random(), np.random.rand(), torch.rand(1).item(), torch.rand(1, generator=stream).item(),
                torch.randint(515, (1,), generator=sampler).item())

    expected = draw()
    draw()
    train.restore_rng(restored["rng"], sampler)
    assert draw() == expected
    with pytest.raises(ValueError):
        train.load_checkpoint(tmp_path, dict(meta, seed=2), sampler)
    with pytest.raises(ValueError):
        train.load_checkpoint(tmp_path, meta, sampler)
    with next(tmp_path.glob("*.pt")).open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        train.load_checkpoint(tmp_path, meta, sampler)


@pytest.mark.parametrize("bad", ["ema", "scheduler", "cursor", "losses"])
def test_invalid_dp_resume_state_fails_closed(bad, tmp_path):
    n, meta = train.INTERVAL, dict(policy="diffusion", seed=2)
    g = torch.Generator().manual_seed(1002)
    state = dict(step=n, cursor=n, manifest=train.digest(meta), losses=torch.zeros(n), rng=dict(sampler=g.get_state()),
                 ema={"weight": torch.ones(1)}, scheduler={"last_epoch": n})
    state[bad] = dict(ema=None, scheduler={"last_epoch": n-1}, cursor=n-1, losses=torch.zeros(n-1))[bad]
    train.save_checkpoint(tmp_path, n, state)
    with pytest.raises(ValueError):
        train.load_checkpoint(tmp_path, meta, g)


def test_duplicate_or_completed_key_stops_before_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CASR_GIT_REVISION", "b"*40)
    monkeypatch.setenv("CASR_ARCHIVE", "a"*64)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda value: None)
    monkeypatch.setattr(train, "load_bank", lambda *args: pytest.fail("must refuse before cache"))
    folder = tmp_path / "train" / train.UNI / train.key("act", 1)
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="duplicate"):
        train.run(tmp_path, None, "act", 1, "train")
    (folder / "completed.json").write_text("{}")
    for phase in ("resume", "validate", "check", "train"):
        with pytest.raises(ValueError, match="complete"):
            train.run(tmp_path, None, "act", 1, phase)


def test_publication_can_resume_but_never_replace_conflicting_artifact(tmp_path):
    src = tmp_path / "new"
    dst = tmp_path / "final"
    src.write_bytes(b"verified")
    train.publish(src, dst)
    train.publish(src, dst)
    src.unlink()
    src.write_bytes(b"different")
    with pytest.raises(ValueError, match="conflicting"):
        train.publish(src, dst)
    assert dst.read_bytes() == b"verified"
    with pytest.raises(ValueError):
        train.verify_steps(SimpleNamespace(state={1: {"step": 7999}, 2: {"step": 8000}}), 8000)
