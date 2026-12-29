"""CPU-only recovery contracts. No optimization, training data or model evaluation."""
from __future__ import annotations

import ast
import copy
import inspect
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from four_policy.recog_dp import recovery, train
from vt_baselines.common import read


class Stub(torch.nn.Linear):
    config = SimpleNamespace(optimizer_lr=1e-4, optimizer_weight_decay=1e-6, optimizer_betas=(.95, .999))

    def get_optim_params(self):
        return self.parameters()


def multiplier(step):
    return step / 500 if step < 500 else .5 * (1 + math.cos(math.pi * (step-500) / 7500))


def fixture(step):
    """Construct an optimizer state directly. Do not call optimizer.step(), even in tests."""
    net = Stub(3, 2)
    opt = train._optimizer(net, True)
    group, = opt.param_groups
    assert isinstance(opt, torch.optim.AdamW)
    assert group["lr"] == 1e-4 and group["betas"] == (.95, .999)
    assert group["weight_decay"] == 1e-6 and group["eps"] == 1e-8 and group["fused"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    assert sched.last_epoch == 0 and sched.get_last_lr() == [0.]
    if step:
        for param in net.parameters():
            opt.state[param] = dict(step=torch.tensor(float(step)), exp_avg=torch.ones_like(param),
                                    exp_avg_sq=torch.full_like(param, 2.))
        group["lr"] = 1e-4 * multiplier(step)
        sched.load_state_dict(dict(sched.state_dict(), last_epoch=step, _step_count=step+1, _last_lr=[group["lr"]]))
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    ema.weight.fill_(.75)
    return net, ema, opt, sched, torch.Generator(device="cpu").manual_seed(1001)


def draws():
    return random.random(), np.random.random(), torch.rand(4).tolist()


@pytest.mark.parametrize("step", (1, 500, 749, 2000, 4000, 6000, 8000))
def test_resume_and_rng(tmp_path, step):
    recovery.seed_all(1)
    parts = fixture(step)
    rows = [{"step": step, "seconds": 4.5}]
    losses = torch.arange(step, dtype=torch.float32)
    recovery.save_boundary(tmp_path, "case", step, *parts, losses, rows)
    expected = draws()
    recovery.seed_all(2)
    other = fixture(0)
    buf = torch.empty(8000)
    assert recovery.resume_boundary(tmp_path, "case", *other, buf) == (step, rows)
    assert draws() == expected
    assert torch.equal(buf[:step], losses)
    for first, second in zip(parts[:2], other[:2]):
        for initial, restored in zip(first.parameters(), second.parameters()):
            assert torch.equal(initial, restored)
    assert other[3].get_last_lr() == [1e-4 * multiplier(step)]
    assert torch.equal(other[4].get_state(), parts[4].get_state())
    for state in other[2].state.values():
        assert torch.all(state["exp_avg"] == 1) and torch.all(state["exp_avg_sq"] == 2)


def test_reject_inconsistent_step_and_foreign_sampler(tmp_path):
    parts = fixture(2000)
    net, _, opt, sched, _ = parts
    recovery.save_boundary(tmp_path, "case", 2000, *parts, torch.zeros(2000), [])
    sched.last_epoch -= 1
    with pytest.raises(ValueError, match="inconsistent"):
        recovery.check_steps(2000, opt, sched)
    sched.last_epoch += 1
    opt.param_groups[0]["lr"] = .1
    with pytest.raises(ValueError, match="inconsistent"):
        recovery.check_steps(2000, opt, sched)
    opt.param_groups[0]["lr"] = sched.get_last_lr()[0]
    opt.state[net.weight]["step"].add_(1)
    with pytest.raises(ValueError, match="inconsistent"):
        recovery.check_steps(2000, opt, sched)
    del opt.state[net.weight]
    with pytest.raises(ValueError, match="inconsistent"):
        recovery.check_steps(2000, opt, sched)
    other = fixture(0)
    with pytest.raises(ValueError, match="foreign"):
        recovery.resume_boundary(tmp_path, "other", *other, torch.empty(8000))
    other[-1].manual_seed(1002)
    with pytest.raises(ValueError, match="sampler"):
        recovery.resume_boundary(tmp_path, "case", *other, torch.empty(8000))


def test_interrupted_publication_preserves_last_valid_boundary(tmp_path, monkeypatch):
    recovery.save_boundary(tmp_path, "case", 2000, *fixture(2000), torch.zeros(2000), [])
    first = read(tmp_path / "latest.json")
    def interrupt(*args, **kwargs):
        raise OSError("interrupted")
    with monkeypatch.context() as m:
        m.setattr(recovery, "publish", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            recovery.save_boundary(tmp_path, "case", 4000, *fixture(4000), torch.zeros(4000), [])
    assert read(tmp_path / "latest.json") == first
    assert recovery.resume_boundary(tmp_path, "case", *fixture(0), torch.empty(8000))[0] == 2000
    recovery.save_boundary(tmp_path, "case", 4000, *fixture(4000), torch.zeros(4000), [])
    last = read(tmp_path / "latest.json")
    assert last["slot"] != first["slot"]
    with (tmp_path / f'resume_{last["slot"]}.pt').open("ab") as fp:
        fp.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        recovery.resume_boundary(tmp_path, "case", *fixture(0), torch.empty(8000))


def test_schedule_without_invoking_optimizer():
    """Only inspect the production predicates. Never run a fit from a unit test."""
    tree = ast.parse(inspect.getsource(train.optimize))
    boundaries = [n for n in ast.walk(tree) if isinstance(n, ast.If) and
                  isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Call)
                  and ast.unparse(n.body[0].value.func) == "save_boundary"]
    assert len(boundaries) == 1
    predicate = boundaries[0].test
    assert ast.unparse(predicate) == "step % 2000 == 0 or pause"
    tests = [ast.unparse(n.test) for n in ast.walk(tree) if isinstance(n, ast.If)]
    assert "step in (1, 10, 50) or step % 250 == 0 or pause" in tests
    assert "step == 1" in tests
