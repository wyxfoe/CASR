"""Paired synthetic training windows. No optimizer, historical data or hardware."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from adaptive_probe import capture_initial, probe, run_probe, PROBE_STEPS
from tacloop.adaptive_readout import AdaptiveReadout, MODES


@pytest.fixture(autouse=True)
def isolate_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1917)
        yield


def fixture(mode, *, opened=True):
    read = AdaptiveReadout(mode)
    if opened:
        nn.init.normal_(read.out.weight, std=0.02)
        for key in ("gate_f", "gate_q", "gate_h"):
            gate = getattr(read, key, None)
            if hasattr(gate, "mlp"):
                nn.init.normal_(gate.mlp[-1].weight, std=0.07)
    model = nn.ModuleDict(dict(
        read=read, state=nn.Linear(9, 512), action=nn.Linear(8, 512),
        projector=nn.Linear(1024, 512), head=nn.Linear(512, 8)
    ))
    sensors = dict(current=torch.randn(3, 64, 1024).half(), length=torch.tensor([0, 3, 31]))
    if mode != "NH":
        sensors["past"] = torch.randn(3, 64, 1024).half()
    if mode != "V":
        sensors["touch"] = torch.randn(3, 16, 512).half()
    if mode not in ("V", "NF"):
        sensors["instant"] = torch.randn(3, 2, 64).half()
    return (model, sensors, torch.randn(3, 9), torch.randn(3, 16, 8),
            torch.randn(3, 16, 8), torch.tensor([0., 0.5, 1.]))


def velocity(model, features, observer=None):
    # Mirror the r1 policy contract. The real backbone is exercised separately.
    read = model["read"]
    current = features["current"].float()
    m0 = model["projector"](current.reshape(-1, 2, 2, 16, 1024).mean(2).flatten(1, 2))
    history = model["projector"](features.get("past", current).float())
    mem = m0, history, features["length"] > 0
    z = tuple(features[k].float() if k in features else None for k in ("touch", "instant"))
    read.observer = observer
    if "net" in model:
        from train_casr_crossed import bind
        return bind({"net": model["net"], "casr": read}, "block1", z, mem)

    def flow(x, tau, global_cond):
        h = model["action"](x) + model["state"](global_cond)[:, None] + tau[:, None, None]
        return model["head"](h + read(h, z, mem))
    return flow


@pytest.mark.parametrize("mode", MODES)
def test_probe_reports_only_comparable_spaces(mode):
    args = fixture(mode)
    ids = [[10, 0], [10, 3], [20, 44]]
    r = probe(*args, velocity_fn=velocity, ids=ids, step=250)
    json.dumps(r, allow_nan=False)
    assert r["mode"] == mode and r["ids"] == ids and r["tau"] == [0.0, 0.5, 1.0]
    assert r["step"] == 250 and r["action_index"] == list(range(16))
    assert r["length"] == [0, 3, 31] and len(r["mse_per_action"]) == 3
    assert all(len(row) == 16 for row in r["mse_per_action"])
    for gate, data in r["gates"].items():
        assert data["all"]["n"] == 48 and data["active"]["n"] == (48 if gate == "gf" else 32)
        assert data["all"]["p05"] <= data["all"]["p95"]
        assert data["all"]["std"] < 1e-6 if mode in ("SS", "IS") else data["all"]["std"] > 0
    g = r["gradients"]
    for k in ("h_read", "m0", "x", "z", "shared_a", "z_summary"):
        if k in g:
            assert g[k]["batch"]["add_error_rel"] < 5e-5
            assert max(g[k]["window"]["add_error_rel"]) < 5e-5
    assert ("shared_a" in g) == (mode in ("SS", "SD"))
    assert ("z_summary" in g) == (mode not in ("V", "SS", "IS"))
    assert ("z" in g) == (mode != "V")
    assert ("attn_q" in g) == (mode not in ("V", "D", "SS", "SD"))
    assert ("attn_f" in g) == (mode not in ("V", "NF"))
    for key in ("attn_f", "attn_q"):
        for part in g.get(key, {}).values():
            assert part["add_error_rel"] < 5e-5
            assert ("cos" in part) == (mode in ("SS", "SD"))
    if mode not in ("V", "D"):
        assert g["z"]["window"]["second"][0] == 0
        assert g["z"]["window"]["second"][1] > 0
        if mode != "NF":
            assert g["z"]["window"]["cos"][0] is None
            assert -1.00001 <= g["z"]["window"]["cos"][1] <= 1.00001
    if mode not in ("V", "SS", "IS"):
        assert g["z"]["batch"]["gate"] > 0
        assert "gate_h" not in g["z"]["batch"]
        assert ("gate_h" in g["h_read"]["batch"]) == (mode != "POS")
    assert r["norms"]["history_visual"][0] == [0.] * 16
    if mode == "DPX":
        assert "query_correction" not in r["norms"] and r["second_route"] == "extra_direct"
        assert r["norms"]["extra_direct"][0] == [0.] * 16


@pytest.mark.parametrize("mode", ["SS", "SD", "IS", "Full", "DPX"])
def test_route_vjps_against_independent_chain_rule(mode):
    """Reconstruct branch cotangents from dL/dY and a fresh LN on the query input."""
    args = fixture(mode)
    model, data, cond, target, noise, tau = args
    record = probe(*args, velocity_fn=velocity)
    sensors = dict(data, touch=data["touch"].float().requires_grad_())
    o = {}
    flow = velocity(model, sensors, observer=o)
    x = torch.lerp(noise, target, tau[:, None, None])
    velocity_pred = flow(x, tau, global_cond=cond)
    mse = (velocity_pred - (target - noise)).square().mean()
    assert mse.item() == pytest.approx(record["loss"])

    def grad(t, wrt, cot=None):
        return torch.autograd.grad(t, wrt, cot, retain_graph=True)

    dy, dq, full_z = grad(mse, (o["y"], o["q"], o["z"]))
    direct = dy * o["gf"].detach()
    if mode == "DPX":
        upstream = dy * o["valid"][:, None, None] * o["gh"].detach()
    else:
        pre = (o["x"] + o["gq"] * o["u"]).detach().requires_grad_()
        upstream, = grad(model["read"].norm_q(pre), pre, dq)
    second = upstream * o["gq"].detach()
    d_z, = grad(o["a"], o["z"], direct)
    q_z, = grad(o["u"], o["z"], second)
    z_gates = []
    if mode not in ("SS", "IS"):
        for key, cot in (("gf", dy * o["f"]), ("gq", upstream * o["u"])):
            term, = grad(o[key], o["z"], cot.sum(-1, keepdim=True))
            z_gates.append(term)
            reported = record["gradients"]["z"]["batch"]["gate_" + key[-1]]
            assert reported == pytest.approx(term.norm().item(), rel=2e-5)
    torch.testing.assert_close(d_z + q_z + sum(z_gates), full_z, atol=1e-8, rtol=5e-5)
    g = record["gradients"]

    def check_direction(data, d, s):
        d, s = d.double().flatten(), s.double().flatten()
        assert data["direct"] == pytest.approx(d.norm().item(), rel=2e-5)
        assert data["second"] == pytest.approx(s.norm().item(), rel=2e-5)
        assert data["dot"] == pytest.approx((d @ s).item(), rel=2e-5)
        assert data["cos"] == pytest.approx(torch.cosine_similarity(d, s, dim=0).item(), abs=1e-6)
        assert data["sum_cos_second"] == pytest.approx(
            torch.cosine_similarity(d + s, s, dim=0).item(), abs=1e-6
        )

    check_direction(g["z"]["batch"], d_z, q_z)
    assert g["z"]["batch"]["fixed"] == pytest.approx((d_z + q_z).norm().item(), rel=2e-5)
    assert g["z"]["batch"]["full"] == pytest.approx(full_z.norm().item(), rel=2e-5)
    assert g["z"]["window"]["full"] == pytest.approx(
        (full_z * len(tau)).flatten(1).norm(dim=1).tolist(), rel=2e-5
    )
    if mode in ("SS", "SD"):
        check_direction(g["shared_a"]["batch"], direct, second)
        params = list(model["read"].attn_f.parameters())

        def vector(cot):
            return torch.cat([v.flatten() for v in grad(o["a"], params, cot)])

        check_direction(g["attn_f"]["qkv"], vector(direct), vector(second))
        assert g["shared_a"]["action"]["second"][2] == pytest.approx(
            (second[2] * len(tau)).norm(dim=-1).tolist(), rel=2e-5
        )


def test_initial_zero_norms_updates_and_strict_json():
    assert PROBE_STEPS == (0, 250, 1000, 4000, 8000)
    args = fixture("SD", opened=False)
    initial = capture_initial(args[0])
    record = run_probe(*args[:-1], 0.25, initial=initial, step=0, velocity_fn=velocity)
    json.dumps(record, allow_nan=False)
    assert record["tau"] == [0.25] * 3
    assert record["updates"]["change_l2"] == 0
    assert record["gradients"]["shared_a"]["batch"]["cos"] is None
    assert record["gradients"]["attn_f"]["qkv"]["direct_over_second"] is None
    assert record["gradients"]["z"]["window"]["cos"] == [None] * 3
    assert record["gradients"]["readout"]["nonzero_tensor_numel"] == 513 * 512
    with torch.no_grad():
        args[0]["read"].out.weight[0, 2] = 0.7
    updated = probe(*args[:-1], 0.25, initial=initial, step=250, velocity_fn=velocity)
    assert updated["updates"]["change_l2"] == pytest.approx(0.7)
    assert updated["updates"]["parameter_l2"]["read.out.weight"]["relative"] is None
    assert record["sha256"] == updated["sha256"]


def test_probe_restores_training_state_and_existing_grads_on_success_and_error():
    args = fixture("Full")
    model, sensors = args[:2]
    model.train()
    read = model["read"]
    read.gate_f.eval()
    read.observer = old = {"sentinel": 42}
    read.out.bias.grad = torch.ones_like(read.out.bias)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    flags = [m.training for m in model.modules()]
    rng = torch.random.get_rng_state()
    precision = torch.get_float32_matmul_precision()

    def checked(model, features, observer):
        assert not any(m.training for m in model.modules())
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
        torch.randn(3)
        return velocity(model, features, observer)

    def fail(model, features, observer):
        checked(model, features, observer)
        raise ValueError("injected failure")

    def verify():
        assert read.observer is old and old == {"sentinel": 42}
        assert flags == [m.training for m in model.modules()]
        assert not read.norm_q._forward_pre_hooks
        assert torch.get_float32_matmul_precision() == precision
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert all(not v.requires_grad for v in sensors.values())
        for name, p in model.named_parameters():
            assert torch.equal(before[name], p)
            if name == "read.out.bias":
                assert torch.all(p.grad == 1)
            else:
                assert p.grad is None

    with torch.inference_mode(), torch.autocast("cpu"):
        record = probe(*args, velocity_fn=checked)
    verify()
    assert record == probe(*args, velocity_fn=checked)
    verify()
    with pytest.raises(ValueError, match="injected failure"):
        probe(*args, velocity_fn=fail)
    verify()


def test_probe_contract_rejects_wrong_mask_and_bad_time():
    args = fixture("D")
    with pytest.raises(ValueError, match="tau"):
        probe(*args[:-1], -0.1, velocity_fn=velocity)
    with pytest.raises(ValueError, match="episode"):
        probe(*args, velocity_fn=velocity, ids=torch.zeros(3))

    def bad_mask(model, features, observer):
        return velocity(model, dict(features, length=features["length"] + 1), observer)

    with pytest.raises(RuntimeError, match="mask"):
        probe(*args, velocity_fn=bad_mask)


def test_real_s3_block1_once_when_backbone_is_installed(monkeypatch):
    from openvitac_fm import build, ORIG
    roots = (ORIG, *(p / "tac-loop/latent-A2A" for p in Path(__file__).resolve().parents))
    source = next((p for p in roots if (p / "roboverse_learn").is_dir()), None)
    if source is None and importlib.util.find_spec("roboverse_learn") is None:
        pytest.skip("external FlowTransformer source unavailable")
    monkeypatch.syspath_prepend(str(source or ORIG))
    monkeypatch.syspath_prepend(str(ORIG))
    args = fixture("SD")
    model = args[0]
    model["net"] = build(9)
    block = model["net"].transformer_blocks[0]
    before = tuple(block._forward_hooks)
    r = probe(*args, velocity_fn=velocity)
    assert tuple(block._forward_hooks) == before
    assert r["gradients"]["attn_f"]["qkv"]["second"] > 0
    assert r["gradients"]["h_read"]["batch"]["add_error_rel"] < 1e-5
