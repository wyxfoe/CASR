"""CPU-only structural checks with synthetic inputs, no optimizer or policy data."""
import pytest
import torch
from torch import nn

from tacloop.adaptive_readout import AdaptiveReadout, MODES


@pytest.fixture(autouse=True)
def isolate_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(748)
        yield


def inputs():
    def rand(*shape):
        return torch.randn(2, *shape, requires_grad=True)

    h = rand(16, 512)
    z = rand(16, 512), rand(2, 64)
    mem = rand(32, 512), rand(64, 512), torch.tensor([True, False])
    return h, z, mem


def live(mode):
    read = AdaptiveReadout(mode)
    nn.init.normal_(read.out.weight, std=0.02)
    for gate in (getattr(read, f"gate_{k}", None) for k in "fqh"):
        if hasattr(gate, "mlp"):
            nn.init.normal_(gate.mlp[-1].weight, std=0.04)
    read.observer = {}
    return read


def attention(module, query, memory):
    # Explicit softmax and head rearrangement, independent of SDPA.
    def heads(tensor):
        return tensor.reshape(2, -1, 8, 64).permute(0, 2, 1, 3)

    q, k, v = heads(module.q(query)), heads(module.k(memory)), heads(module.v(memory))
    weights = torch.softmax(q @ k.transpose(-1, -2) / 8, dim=-1)
    return (weights @ v).permute(0, 2, 1, 3).reshape(2, 16, 512)


@pytest.mark.parametrize("mode", MODES)
def test_initial_identity_and_gradient_frontier(mode):
    read = AdaptiveReadout(mode)
    h, z, mem = inputs()
    read.observer = obs = {}
    if mode == "V":
        z = None, None
    if mode == "NF":
        z = z[0], None
    d = read(h, z, mem)
    assert torch.equal(h + d, h)
    gates = {"gh"} if mode == "V" else {"gh", "gf", "gq"}
    if mode == "D":
        gates.remove("gq")
    if mode == "NF":
        gates.remove("gf")
    assert gates == obs.keys() & {"gf", "gq", "gh"}
    for key in gates:
        assert obs[key].shape == (2, 16, 1)
        assert torch.all(obs[key] == 0.5)
    # A nonzero cotangent is required at the initially zero output.
    loss = (d * torch.randn_like(d)).sum()
    grad = torch.autograd.grad(loss, tuple(read.parameters()))
    assert {n for (n, _), g in zip(read.named_parameters(), grad) if g.count_nonzero()} == {
        "out.weight", "out.bias"
    }
    # With only the output open, the dynamic gates' last layers are reachable.
    nn.init.normal_(read.out.weight, std=0.02)
    loss = read(h, z, mem).square().mean()
    grads = torch.autograd.grad(loss, tuple(read.parameters()))
    for (name, _), g in zip(read.named_parameters(), grads):
        if "gate_" in name:
            assert bool(g.count_nonzero()) == (".mlp.0." not in name)


@pytest.mark.parametrize("mode", MODES)
def test_formula_and_emitted_edges(mode):
    read = live(mode)
    h, (z, e), (m, past, valid) = inputs()
    actual = read(h, (z, e), (m, past, valid))
    o = read.observer
    assert o["h"] is h and o["delta"] is actual
    assert ("z" in o) == (mode != "V")
    assert ("z_summary" in o) == (mode not in ("V", "SS", "IS"))
    assert ("a" in o and "f" in o and "route_f" in o) == (mode not in ("V", "NF"))
    assert ("u" in o and "route_q" in o) == (mode not in ("V", "D"))

    with torch.no_grad():
        hn = read.norm_h(h)
        c = attention(read.attn_cur, hn, read.norm_m(m))
        torch.testing.assert_close(o["c"], c)
        x = read.norm_x(h + c)
        torch.testing.assert_close(o["x"], x)
        y = c
        if mode != "V":
            zn = read.norm_z(z)
        if mode not in ("V", "NF"):
            a = attention(read.attn_f, x, zn)
            f = a + read.instant(torch.cat((e[:, 0], e[:, 1]), -1))[:, None]
            torch.testing.assert_close(o["f"], f)
            y = y + o["gf"] * f
        if mode not in ("V", "D"):
            u = a if mode in ("SS", "SD") else attention(read.attn_q, x, zn)
            torch.testing.assert_close(o["u"], u)
            weighted = o["gq"] * u
        q = read.norm_q(x if mode in ("V", "D", "DPX") else x + weighted)
        torch.testing.assert_close(o["q"], q)
        r = attention(read.attn_hist, q, read.norm_m(past))
        torch.testing.assert_close(o["r"][0], r[0])
        y = y + valid[:, None, None] * o["gh"] * (r + weighted if mode == "DPX" else r)
        torch.testing.assert_close(o["y"], y)
        torch.testing.assert_close(actual, read.out(y + read.ff(read.norm_out(y))))
    if mode in ("SS", "SD"):
        assert o["a"] is o["u"] and not hasattr(read, "attn_q")
        total, direct, query = torch.autograd.grad(
            actual.square().mean(), (o["a"], o["route_f"], o["route_q"])
        )
        assert direct.norm() > 0 and query.norm() > 0 and query[1].count_nonzero() == 0
        torch.testing.assert_close(total, direct + query)
    read.observer = None
    assert torch.equal(actual, read(h, (z, e), (m, past, valid)))


@pytest.mark.parametrize("mode", MODES)
def test_dependencies_and_active_weights(mode):
    read = live(mode)
    h, (z, e), (m0, history, valid) = inputs()
    with torch.no_grad():
        history[1].fill_(float("nan"))
    delta = read(h, (z, e), (m0, history, valid))
    o = read.observer
    assert torch.isfinite(delta).all()
    for key in ("gh", "c", "x", "q", "r"):
        gz, ge = torch.autograd.grad(o[key].square().mean(), (z, e),
                                     retain_graph=True, allow_unused=True)
        assert ge is None
        depends = key in ("q", "r") and mode not in ("V", "D", "DPX")
        assert (gz is not None and gz.norm() > 0) == depends
    delta.square().mean().backward()
    assert h.grad.norm() > 0 and m0.grad.norm() > 0 and history.grad[0].norm() > 0
    assert history.grad[1].count_nonzero() == 0
    assert (z.grad is None) == (mode == "V")
    assert (e.grad is None) == (mode in ("V", "NF"))
    if z.grad is not None:
        assert z.grad[0].norm() > 0
        assert bool(z.grad[1].count_nonzero()) == (mode != "NF")
    if e.grad is not None:
        assert e.grad[0].norm() > 0 and e.grad[1].norm() > 0
    for name, p in read.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        # Constant key bias shifts every logit equally and cancels in softmax.
        if not name.endswith(".k.bias"):
            assert p.grad.norm() > 0, name


@pytest.mark.parametrize("mode", ["Full", "POS", "SD", "IS"])
def test_gate_inputs_and_position_control(mode):
    read = live(mode)
    h, (z, e), mem = inputs()
    read(h, (z, e), mem)
    o = read.observer
    if mode == "IS":
        assert all(o[k].unique().numel() == 1 for k in ("gf", "gq", "gh"))
        assert all(getattr(read, f"gate_{k}").logit.numel() == 1 for k in "fqh")
        return
    means = torch.cat((z[:, :8].mean(1), z[:, 8:].mean(1)), -1)
    torch.testing.assert_close(o["z_summary"][:, 0], means)
    action = read.norm_h(read.positions.expand_as(h) if mode == "POS" else h)
    vision = mem[0].mean(1, keepdim=True).expand_as(h)
    for key in ("f", "q", "h"):
        pieces = [action, vision]
        if key != "h":
            pieces.append(means[:, None].expand(-1, 16, -1))
        expected = getattr(read, f"gate_{key}").mlp(torch.cat(pieces, -1)).sigmoid()
        gate = o["g" + key]
        torch.testing.assert_close(gate, expected)
        assert gate[0].std() > 0
        dh, dz, de, dm, dp = torch.autograd.grad(
            gate.sum(), (h, z, e, *mem[:2]), retain_graph=True, allow_unused=True
        )
        assert (dh is None) == (mode == "POS")
        assert (dz is None) == (key == "h")
        assert dm.norm() > 0 and de is None and dp is None
    assert torch.autograd.grad(o["a"].sum(), h)[0].norm() > 0


def test_budget_reload_and_isolation():
    assert MODES == ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")
    full = live("Full")
    assert set(full.attn_f.parameters()).isdisjoint(full.attn_q.parameters())
    size = lambda model: sum(p.numel() for p in model.parameters())
    assert size(full) - size(live("SD")) == size(full.attn_q)
    h, z, mem = inputs()
    with torch.no_grad():
        result = full(h, z, mem)
        for mode in ("DPX", "Full", "NH", "POS"):
            read = AdaptiveReadout(mode)
            read.load_state_dict(full.state_dict(), strict=True)
            assert size(read) == size(full)
            # NH's content substitution is upstream of this module.
            assert torch.equal(result, read(h, z, mem)) == (mode in ("Full", "NH"))
        z_rev, mem_rev = [tuple(v.flip(0) for v in seq) for seq in (z, mem)]
        torch.testing.assert_close(result, full(h.flip(0), z_rev, mem_rev).flip(0))


def test_no_history_and_cached_fp16():
    h, z, (m0, history, valid) = inputs()
    read = live("NF")
    valid.zero_()
    with torch.no_grad():
        history.fill_(float("nan"))
        y = read(h, (z[0].half(), None), (m0, history, valid))
        assert torch.isfinite(y).all()
        assert torch.equal(read.observer["y"], read.observer["c"])
    read = live("Full")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = read(h, tuple(t.half() for t in z), (m0, history, valid))
    assert torch.isfinite(result).all() and read.observer["gf"].dtype == torch.float32
    result.float().square().mean().backward()
    assert z[0].grad.norm() > 0 and z[1].grad.norm() > 0


def test_reject_unknown_mode_and_bad_shapes():
    with pytest.raises(ValueError):
        AdaptiveReadout("full")
    read = live("Full")
    h, z, mem = inputs()
    with pytest.raises(ValueError, match="boolean"):
        read(h, z, (*mem[:2], mem[2].float()))
    with pytest.raises(ValueError, match="instantaneous"):
        read(h, (z[0], None), mem)
    with pytest.raises(ValueError, match="finger-major"):
        read(h, (z[0][:, :8], z[1]), mem)
    with pytest.raises(ValueError, match="current"):
        read(h, z, (mem[1], mem[1], mem[2]))
