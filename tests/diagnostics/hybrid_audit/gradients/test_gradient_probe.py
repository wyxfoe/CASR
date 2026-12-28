"""CPU checks against independent autograd edges, using only synthetic tensors."""

from contextlib import ExitStack
import csv
import hashlib
import json
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from scripts.diagnostics.hybrid_audit.gradients import analyze, probe as gradients
from tacloop.casr import CASR


@pytest.fixture(scope="module")
def native():
    # The official factory imports latent-A2A from a sibling checkout.
    # A nested git worktree can instead find it next to an enclosing root.
    from openvitac_fm import build, ORIG
    from train_casr_crossed import bind

    roots = (ORIG, *(p / "tac-loop/latent-A2A" for p in Path(__file__).resolve().parents))
    package = next((p for p in roots if (p / "roboverse_learn").is_dir()), None)
    if package is None and importlib.util.find_spec("roboverse_learn") is None:
        pytest.skip("requires the original RoboVerse flow_net.py")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(package or ORIG))
        # build() also inserts ORIG when the source lives in a nested worktree.
        patch.syspath_prepend(str(ORIG))

        def case(mode="hybrid", n=2, dim=32, site="block1", frozen=False):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(107)
                parts = nn.ModuleDict(dict(
                    net=build(dim), casr=CASR(fusion=mode, zero_init_out=False),
                    memory=nn.Identity(),  # projected memory is already bound
                )).eval()
                if frozen:
                    parts.requires_grad_(False)
                z, m = torch.randn(n, 16, 512), torch.randn(n, 64, 512)
                x, target = torch.randn(n, 16, 8), torch.randn(n, 16, 8)
                return (parts, bind(parts, site, z, m), x, torch.linspace(0, 1, n),
                        torch.randn(n, dim), target)
        yield case


def _hook_state(parts):
    return [(tuple(m._forward_hooks), tuple(m._forward_pre_hooks),
             tuple(m._backward_hooks)) for m in parts.modules()]


def _reference(parts, forward, x, tau, cond, target):
    """Use the actual MulBackward edge, without the probe's gate formula."""
    x = x.detach().requires_grad_(True)
    c = parts["casr"]
    taps = []
    with ExitStack() as stack:
        for layer in (c.drop, c.norm_q, c.norm_out):
            handle = layer.register_forward_hook(lambda _, a, y: taps.append(a[0]))
            stack.callback(handle.remove)
        v = forward(x, tau, global_cond=cond)
    t, q, direct, y, _ = taps
    assert direct is t
    edge = torch.autograd.graph.GradientEdge(*y.grad_fn.next_functions[1])
    assert edge.node.name().startswith("MulBackward")
    params = [p for m in (c.q_act, c.k_tac, c.v_tac) for p in m.parameters()]

    def derivative(loss, i, weights=True):
        wrt = (t, *params) if weights else (t,)
        dq, dd = torch.autograd.grad(loss, (q, edge), retain_graph=True)
        branches = [torch.autograd.grad(where, wrt, upstream, retain_graph=True)
                    for where, upstream in ((q, dq), (edge, dd))]
        combined = torch.autograd.grad(loss, (*wrt, x, c.tac_gate), retain_graph=True)
        branches.append(combined[:-2])
        result = {"t": torch.stack([a[0][i] for a in branches]).double(),
                  "gate": combined[-1].item(), "x": combined[-2][i].norm().item()}
        assert combined[0][1-i].count_nonzero().item() == 0
        if weights:
            for k, name in enumerate(("q_act", "k_tac", "v_tac")):
                result[name] = torch.stack([
                    torch.cat([u.flatten() for u in a[1+2*k:3+2*k]]) for a in branches
                ]).double()
            result["p"] = torch.cat([result[k] for k in ("q_act", "k_tac", "v_tac")], 1)
        return result
    return (v - target).square(), derivative


def _check_metrics(o, space, name, entry, vectors, suffix=""):
    q, d, s = vectors.flatten(1)
    qn, dn, sn = q.norm(), d.norm(), s.norm()
    dot = q @ d
    assert qn > 0 and dn > 0
    torch.testing.assert_close(q + d, s, atol=1e-7, rtol=1e-5)
    expected = dict(query_l2=qn, direct_l2=dn, sum_l2=sn, dot=dot, ratio=qn/dn,
                    cos=dot/(qn*dn), neg=(dot < 0).double(), cancel=1-sn/(qn+dn),
                    direct_on_query=dot/qn**2, query_on_direct=dot/dn**2)
    for k, value in expected.items():
        key = f"{space}_{name}_{k}{suffix}"
        actual = o[key][entry].item()
        # A projected effect scales the cosine by the norm ratio, which
        # can amplify roundoff near a right angle. Compare in cosine units.
        factor = {"direct_on_query": qn/dn, "query_on_direct": dn/qn,
                  "dot": 1/(qn*dn)}.get(k, 1.0)
        assert float(actual * factor) == pytest.approx(float(value * factor),
                                                       abs=2e-7, rel=2e-5), key


def test_native_hybrid_exact_vjp_and_per_example_weights(native):
    args = native(dim=36)
    o = gradients.probe(*args)
    err, derivative = _reference(*args)
    saved = {}
    for i in range(2):
        for loss, sq in (("joint", err[..., :7]), ("grip", err[..., 7:]), ("total", err)):
            truth = derivative(sq[i].mean(), i)
            saved[loss] = truth
            for space in ("t", "p", "q_act", "k_tac", "v_tac"):
                _check_metrics(o, space, loss, i, truth[space])
            assert o[f"gate_{loss}"][i].item() == pytest.approx(truth["gate"], abs=1e-7)
            assert o[f"x_{loss}_l2"][i].item() == pytest.approx(truth["x"])
            for h in range(16):
                _check_metrics(o, "t", loss, (i, h), truth["t"][:, h], "_slot")
                single = derivative(sq[i, h].mean(), i, weights=False)
                _check_metrics(o, "t", loss, (i, h), single["t"], "_h")
                assert single["t"][2, (h+1) % 16].norm() > 0  # cross-slot mixing
        for space in ("t", "p", "q_act", "k_tac", "v_tac"):
            joint, grip = (saved[k][space].flatten(1) for k in ("joint", "grip"))
            for label, a, b in (("query", 0, 0), ("direct", 1, 1), ("sum", 2, 2),
                                ("query_direct", 0, 1), ("direct_query", 1, 0)):
                v = (joint[a] @ grip[b]) / (joint[a].norm() * grip[b].norm())
                assert o[f"{space}_jg_{label}_cos"][i].item() == pytest.approx(v.item(), abs=5e-7)


@pytest.mark.parametrize("mode,site,frozen", [
    ("vision", "block1", False), ("parallel", "block1", False),
    ("query", "input", False), ("hybrid", "block1", True),
])
def test_standalone_read_only_all_modes(native, mode, site, frozen):
    spec = importlib.util.spec_from_file_location("standalone_c", gradients.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, f, x, tau, cond, target = native(mode, n=5, site=site, frozen=frozen)
    torch.testing.assert_close(tau, torch.tensor([0, .25, .5, .75, 1.]))
    with torch.no_grad():
        expected = (f(x, tau, global_cond=cond) - target).square()
    calls = []
    before = [(p._version, p.requires_grad, p.grad) for p in model.parameters()]
    rng = torch.get_rng_state()
    with torch.no_grad(), model["casr"].register_forward_hook(lambda *a: calls.append(1)):
        hooks = _hook_state(model)
        o = module.probe(model, f, x, tau, cond, target)
        assert hooks == _hook_state(model)
    assert calls == [1] and not x.requires_grad
    assert set(analyze.validate(o)) == set(o)
    assert before == [(p._version, p.requires_grad, p.grad) for p in model.parameters()]
    assert torch.equal(rng, torch.get_rng_state())
    assert all(t.shape in ((5,), (5, 16)) and t.dtype == torch.float32
               and t.device == x.device and not t.requires_grad for t in o.values())
    for name, a in (("fm_mse", expected), ("fm_joint_mse", expected[..., :7]),
                    ("fm_grip_mse", expected[..., 7:])):
        torch.testing.assert_close(o[name], a.mean((1, 2)), rtol=0, atol=0)
        torch.testing.assert_close(o[name + "_h"], a.mean(2), rtol=0, atol=0)
    for name in ("joint", "grip", "total"):
        for space in ("t", "p", "q_act", "k_tac", "v_tac"):
            for suffix in (("", "_h", "_slot") if space == "t" else ("",)):
                base = f"{space}_{name}_"
                q, d, s, cos, neg = (o[base + k + suffix] for k in
                                     ("query_l2", "direct_l2", "sum_l2", "cos", "neg"))
                assert (q > 0).all().item() == (mode in ("hybrid", "query"))
                assert (d > 0).all().item() == (mode in ("hybrid", "parallel"))
                if mode != "hybrid":
                    assert torch.equal(s, q + d)
                    assert cos.isnan().all() and neg.isnan().all()
                else:
                    assert cos.isfinite().all()
                    torch.testing.assert_close(s.square(), q.square() + d.square() + 2*q*d*cos)
        assert (o[f"zn_{name}_l2"] > 0).all().item() == (mode != "vision")
        if mode in ("vision", "query"):
            assert o[f"gate_{name}"].count_nonzero() == 0
    assert all((v < 1e-5).all() for k, v in o.items() if k.startswith("check_"))


def test_zero_error_is_distinct_from_a_disconnected_route(native):
    model, f, x, tau, cond, _ = native(n=1)
    with torch.no_grad():
        target = f(x, tau, global_cond=cond)
    o = gradients.probe(model, f, x, tau, cond, target)
    assert o["query_active"].item() == o["direct_active"].item() == 1
    assert o["t_total_sum_l2"].item() == o["p_total_sum_l2"].item() == 0
    assert o["t_joint_cos_h"].isnan().all() and o["p_jg_sum_cos"].isnan().all()
    analyze.validate(o)


def test_wrong_forward_and_failure_cleanup(native):
    model, f, *inputs = native(n=1)
    hooks = _hook_state(model)

    def repeated(x, tau, global_cond):
        f(x, tau, global_cond)
        return f(x, tau, global_cond)

    def crash(x, tau, global_cond):
        f(x, tau, global_cond)
        raise RuntimeError("caller failure")

    with pytest.raises(ValueError, match="repeated"):
        gradients.probe(model, repeated, *inputs)
    assert _hook_state(model) == hooks
    with pytest.raises(RuntimeError, match="caller failure"):
        gradients.probe(model, crash, *inputs)
    assert _hook_state(model) == hooks
    with pytest.raises(ValueError, match="one native"):
        gradients.probe(model, model["net"], *inputs)
    assert _hook_state(model) == hooks
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        gradients.probe(model, f, *inputs)
    with pytest.raises(ValueError, match="tau outside"):
        gradients.probe(model, f, inputs[0], torch.full_like(inputs[1], 1.1), *inputs[2:])
    with pytest.raises(ValueError, match="FP32"):
        gradients.probe(model, f, inputs[0].double(), *inputs[1:])
    with pytest.raises(ValueError, match="non-finite"):
        gradients.probe(model, f, *inputs[:-1], torch.full_like(inputs[-1], torch.nan))
    assert _hook_state(model) == hooks


def test_gram_identity_including_bias_and_rank_deficiency():
    rng = torch.Generator().manual_seed(394)
    x = torch.randn(5, 16, 13, generator=rng)
    u = torch.randn(5, 9, 16, 21, generator=rng)
    for z in (x, x[:, :1].expand_as(x)):
        actual = gradients._param_gram(z, u)
        w = (u.double().transpose(-1, -2) @ z[:, None].double()).flatten(2)
        b = u.double().sum(2)
        batch = torch.cat((w, b), dim=2)
        torch.testing.assert_close(actual, batch @ batch.transpose(1, 2), rtol=1e-12, atol=1e-10)


def test_signed_gate_and_antiparallel_vectors():
    q = torch.tensor([[1., 2., 3.]])
    gate = torch.tensor([-.5])
    paths = gradients._paths(dict(t=q * 0, y=q * 2, query=q), gate)
    vectors = torch.stack(paths * 3, 1).double()
    o = {}
    gradients._metrics(o, "t", vectors @ vectors.transpose(1, 2))
    assert o["t_total_cos"].item() == -1
    assert o["t_total_sum_l2"].item() == 0
    assert o["t_total_cancel"].item() == o["t_total_neg"].item() == 1
    assert o["t_total_direct_on_query"].item() == -1
    assert o["t_jg_sum_cos"].isnan().all()


def test_frozen_grid_join_summary_and_corruption(native, tmp_path):
    model, f, x, _, cond, target = native(n=10)
    times = torch.tensor(analyze.TAU, dtype=torch.float32).repeat_interleave(2)
    out = gradients.probe(model, f, x, times, cond, target)
    grid = {k: v.numpy().reshape(5, 2, *v.shape[1:]) for k, v in out.items()}
    primary = tmp_path / "C_gradients/primary"
    features = tmp_path / "B_features/primary"
    shared = tmp_path / "shared"
    for folder in (primary, features, shared):
        (folder / "draw").mkdir(parents=True)
    windows = shared / "draw/windows.csv"
    windows.write_text("row,split,episode,t,phase,gradient\n"
                       "12,val,9,7,approach,1\n2,train,44,6,transfer,1\n5,val,10,29,approach,0\n")
    path = primary / "draw/hybrid_s0.npz"
    np.savez(path, rows=[2, 12], tau=analyze.TAU, **grid)
    # This synthetic receipt describes the frozen 32/36-D primary run.
    sidecar = dict(task="draw", key="hybrid_s0", role="gradients", smoke=False,
                   n=2, tau=analyze.TAU.tolist(), precision="highest",
                   probe=analyze.PROBE_SHA,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    ref = np.column_stack((grid["fm_mse"][:, 1], np.ones(5), grid["fm_mse"][:, 0]))
    np.savez(features / "draw/hybrid_s0.npz", rows=[12, 5, 2], tau=analyze.TAU, fm_mse=ref,
             replay=np.zeros((16, 16, 8)))
    review = tmp_path / "review"
    args = [str(primary), "--out", str(review), "--features", str(features), "--by-phase",
            "--tasks", "draw", "--seeds", "0", "--modes", "hybrid"]
    analyze.main(args)
    audit = json.loads((review / "audit.json").read_text())
    assert audit["files"][0]["max_fm_gap"] == 0 and audit["files"][0]["receipt_checked"]
    assert audit["tables"] == {"fm": 20, "mixed": 100, "pairs": 600, "steps": 960}
    with (review / "fm.csv").open() as f:
        for row in csv.DictReader(f):
            it = int(float(row["tau"]) * 4)
            ix = 0 if row["split"] == "train" else 1
            assert float(row["fm_mse"]) == grid["fm_mse"][it, ix]
    with (review / "mixed.csv").open() as f:
        for row in csv.DictReader(f):
            source = sum(float(row[k]) for k in ("qj_dj", "qg_dg", "qj_dg", "qg_dj"))
            assert source == pytest.approx(float(row["total"]), abs=1e-5, rel=1e-4)
    with pytest.raises(SystemExit):
        analyze.main(args)
    index = analyze._index(windows)
    with pytest.raises(ValueError, match="filename"):
        analyze.read_grid(path, index, "vision")
    with pytest.raises(ValueError, match="missingness"):
        analyze.validate(dict(grid, p_joint_cos=np.full((5, 2), np.nan)))
    with pytest.raises(ValueError, match="horizon mean"):
        analyze.validate(dict(grid, fm_mse=grid["fm_mse"] * 2))
    with pytest.raises(ValueError, match="sign"):
        analyze.validate(dict(grid, t_total_neg=1 - grid["t_total_neg"]))
    with pytest.raises(ValueError, match="tau|flow time"):
        analyze._axes(dict(rows=np.array([2, 12]), tau=analyze.TAU[::-1]), {2, 12})
    with pytest.raises(ValueError, match="duplicate"):
        analyze._axes(dict(rows=np.array([2, 2]), tau=analyze.TAU), {2, 12})
    with pytest.raises(ValueError, match="receipt"):
        path.with_suffix(".json").write_text(json.dumps(dict(sidecar, sha256="wrong")))
        analyze.read_grid(path, index, "hybrid")


def test_sim14_shared_35d_condition(native):
    model, f, x, tau, history, target = native(n=3, dim=35)
    cond = torch.cat((history[:, :32], torch.eye(3)), 1)
    with torch.no_grad():
        expected = (f(x, tau, global_cond=cond) - target).square().mean((1, 2))
    result = gradients.probe(model, f, x, tau, cond, target)
    torch.testing.assert_close(result["fm_mse"], expected, atol=0, rtol=0)
    assert result["p_total_cos"].isfinite().all()
