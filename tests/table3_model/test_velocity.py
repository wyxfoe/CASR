"""Test the real four-block training and probe calls with synthetic cache data."""
from contextlib import ExitStack

import pytest
import torch

from .reference import CURRENT, PARENTS, ROWS, VISION, channels, memories


@pytest.mark.parametrize("row", ROWS)
def test_cached_training_path_block1_and_gradients(row, activate):
    from adaptive_bank import Bank
    from adaptive_policy import make_policy, velocity
    from adaptive_probe import probe
    from openvitac_fm import loss

    model = make_policy(row, "recog07", 0, "cpu")
    net, read, memory = model["net"], model["casr"], model["memory"]
    c, target, eps = torch.randn(3, 9), torch.randn(3, 16, 8), torch.randn(3, 16, 8)
    tau = torch.tensor([.1, .5, .9])
    bank = Bank.__new__(Bank)
    bank.features = dict(current=torch.randn(3, 64, 1024).half(), past=torch.randn(3, 64, 1024).half(),
                         length=torch.tensor([4, 0, 31]), touch=torch.randn(3, 16, 512).half(),
                         instant=torch.randn(3, 2, 64).half())
    f = bank.batch(row, torch.arange(3))
    assert set(f) == channels(row)
    if row in PARENTS:
        for extra in bank.features.keys() - f.keys():
            with pytest.raises(ValueError):
                velocity(model, {**f, extra: bank.features[extra]})

    # Preserve the training initialization, then open only this test instance.
    with torch.no_grad():
        initial = {}
        initial_v = velocity(model, f, initial)(eps, tau, c)
        assert torch.equal(initial_v, net(eps, tau, global_cond=c))
        assert initial["delta"].count_nonzero() == 0
        for key in (["gh"] if row in VISION else ["gh", "gq"]):
            assert initial[key].shape == (3, 16, 1)
            assert torch.all(initial[key] == .5)
    activate(read)
    for name in f.keys() - {"length"}:
        f[name].requires_grad_(True)
    obs, projected, first, second = {}, [], [], []
    blocks = net.transformer_blocks
    with ExitStack() as hooks:
        hooks.enter_context(memory.register_forward_hook(
            lambda _, args, out: projected.append((args, out))))
        hooks.enter_context(blocks[0].register_forward_hook(
            lambda _, args, out: first.append(out)))
        hooks.enter_context(blocks[1].register_forward_pre_hook(
            lambda _, args: second.append(args[0])))
        loss_value = loss(velocity(model, f, observer=obs), c, target, eps, tau)
    assert len(projected) == len(first) == len(second) == 1
    assert torch.equal(first[0], obs["h"])
    assert torch.equal(second[0], first[0] + obs["delta"])
    assert torch.equal(obs["valid"], f["length"].gt(0))
    assert torch.equal(obs["y"][1], obs["c"][1])
    assert not blocks[0]._forward_hooks and read.observer is None
    (a, b), (m0, mp) = projected[0]
    source = f["current"] if row in CURRENT else f["past"]
    assert a is f["current"] and b is source
    with torch.no_grad():
        expected = memories(memory.state_dict(), f["current"], source)
        torch.testing.assert_close((m0, mp), expected)
        assert m0.shape == (3, 32, 512) and mp.shape == (3, 64, 512)
    loss_value.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        # A constant key bias cancels under the softmax in exact arithmetic.
        if not name.endswith(".k.bias"):
            assert p.grad.count_nonzero() > 0, name
    assert f["current"].grad.float().norm(dim=-1).min() > 0
    for name in ("past", "touch"):
        if name in f:
            grad = f[name].grad.float()
            assert grad[1].count_nonzero() == 0
            assert grad[[0, 2]].norm(dim=-1).min() > 0
    model.zero_grad(set_to_none=True)

    # CPU autocast exercises gate promotion and observer neutrality with the
    # training dtype. The host-specific deployment check runs separately.
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = {}
        observed = velocity(model, f, mixed)(eps, tau, c)
        plain = velocity(model, f)(eps, tau, c)
        assert torch.equal(observed, plain) and torch.isfinite(observed).all()
        assert torch.equal(mixed["y"][1], mixed["c"][1])
        for gate in ("gh", "gq"):
            if gate in mixed:
                assert mixed[gate].dtype == torch.float32

    # The actual diagnostic must identify the variant and its second route.
    record = probe(model, f, c, target, eps, tau)
    assert record["mode"] == row
    assert set(record["sha256"]) == {*channels(row), "cond", "x1", "noise", "tau"}
    assert set(record["gates"]) == ({"gh"} if row in VISION else {"gh", "gq"})
    if row in VISION:
        assert record["second_route"] is None and "z" not in record["gradients"]
    else:
        post = row == "NF_POST"
        assert record["second_route"] == ("extra_direct" if post else "query")
        assert ("extra_direct" in record["norms"]) == post
        assert ("query_correction" in record["norms"]) != post
        touch = record["gradients"]["z"]["window"]["full"]
        assert touch[0] > 0 and touch[1] == 0 and touch[2] > 0
    assert model.training and read.observer is None and not blocks[0]._forward_hooks
    assert all(p.grad is None for p in model.parameters())
