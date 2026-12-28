"""CPU-only checks with synthetic inputs, the real CASR and native bind()."""

from contextlib import ExitStack
import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

from openvitac_fm import ORIG, build
from tacloop.casr import CASR, FUSION_MODES
from train_casr_crossed import bind


ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location(
    "standalone_b", ROOT / "scripts/diagnostics/hybrid_audit/features/probe.py")
features = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(features)


@pytest.fixture(scope="module", params=[32, 35, 36])
def net(request):
    # A linked worktree may be several levels below the sibling repository.
    paths = [ORIG, *(p / "tac-loop/latent-A2A" for p in ROOT.parents)]
    original = next((p for p in paths if (p / "roboverse_learn").is_dir()), None)
    if original is None:
        pytest.skip("requires the original four-block FM-DiT")
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        patch.setattr(sys, "path", [str(original), *sys.path])
        torch.manual_seed(41)
        yield build(request.param).eval()


def fixture(net, mode="hybrid", site="block1", *, zero=False, b=5):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        casr = CASR(fusion=mode, zero_init_out=zero)
        with torch.no_grad():
            casr.tac_gate.fill_(-0.375)
        parts = nn.ModuleDict(dict(net=net, casr=casr, memory=nn.Identity())).eval()
        z, mem = torch.randn(b, 16, 512), torch.randn(b, 64, 512)
        x = torch.randn(b, 16, 8, requires_grad=True)
        tau = torch.linspace(0., 1., b)
        c = torch.randn(b, net.cond_embed.in_features)
        return parts, bind(parts, site, z, mem), x, tau, c, torch.randn_like(x)


def hooks(parts):
    return [(tuple(m._forward_pre_hooks), tuple(m._forward_hooks)) for m in parts.modules()]


def close(x, y):
    torch.testing.assert_close(x, y, rtol=3e-5, atol=2e-6)


@pytest.mark.parametrize("mode", FUSION_MODES)
def test_one_native_call_and_metrics(net, mode):
    model, forward, x, tau, c, target = fixture(net, mode)
    casr = model["casr"]
    before_hooks = hooks(model)
    before = [v.clone() for v in (x, tau, c, target)]
    state = {k: v._version for k, v in model.named_parameters()}
    with torch.no_grad():
        reference = forward(x, tau, global_cond=c)

    seen, calls = {}, []

    def collect(name):
        def record(_, args, result):
            assert not torch.is_grad_enabled()
            assert name not in seen
            seen[name] = args[0], result
        return record

    def once(x, tau, global_cond):
        calls.append(forward(x, tau, global_cond=global_cond))
        return calls[-1]

    with ExitStack() as stack:
        for name in ("norm_h", "norm_q", "norm_out", "ff", "out", "q_act", "k_tac",
                     "v_tac", "q_vid", "k_vid", "v_vid", "casr"):
            layer = casr if name == "casr" else getattr(casr, name)
            stack.callback(layer.register_forward_hook(collect(name)).remove)
        external = hooks(model)
        rng = torch.get_rng_state()
        out = features.probe(model, once, x, tau, c, target)
        assert torch.equal(rng, torch.get_rng_state())
        assert hooks(model) == external
    assert hooks(model) == before_hooks and torch.is_grad_enabled()
    assert len(calls) == 1 and torch.equal(calls[0], reference)
    assert all(torch.equal(v, w) for v, w in zip(before, (x, tau, c, target)))
    assert state == {k: v._version for k, v in model.named_parameters()}
    assert all(p.grad is None for p in model.parameters()) and x.grad is None
    assert len(out) == 159 and sum(v.ndim == 2 for v in out.values()) == 43
    for key, value in out.items():
        assert value.dtype == torch.float32 and value.device == x.device and not value.requires_grad
        assert value.shape == ((len(x), 16) if key.endswith("_h") and value.ndim == 2 else (len(x),))
        assert not value.isinf().any()
    sq = (reference - target).square()
    assert torch.equal(out["fm_mse"], sq.mean((1, 2)))
    close(out["fm_mse_h"], sq.mean(-1))
    close(out["fm_mse"], (7 * out["fm_joint_mse"] + out["fm_grip_mse"]) / 8)
    assert torch.equal(out["flow_tau"], tau) and out["read_after_block1"].eq(1).all()

    def attention(q, k, v):
        qs, ks, vs = [seen[n][1].unflatten(-1, (8, 64)) for n in (q, k, v)]
        prob = torch.einsum("bihd,bjhd->bhij", qs, ks).div(8).softmax(-1)
        return torch.einsum("bhij,bjhd->bihd", prob, vs).flatten(-2), prob

    t, pt = attention("q_act", "k_tac", "v_tac")
    rv, pv = attention("q_vid", "k_vid", "v_vid")
    h, hn = seen["norm_h"]
    q_pre, q = seen["norm_q"]
    y, yn = seen["norm_out"]
    yf, evidence = seen["out"]
    values = dict(h=h, hn=hn, q_pre=q_pre, q=q, q_vid=seen["q_vid"][1], rv=rv, y=y,
                  yn=yn, ff=seen["ff"][1], y_ff=yf, evidence=evidence, injected=h+evidence)
    query, direct = mode in ("query", "hybrid"), mode in ("parallel", "hybrid")
    close(q_pre, hn + t if query else hn)
    close(y, rv - 0.375 * t if direct else rv)
    assert out["uses_tactile_query"].eq(int(query)).all()
    assert out["uses_tactile_residual"].eq(int(direct)).all()
    if direct:
        values["gate_t"] = -0.375 * t
        assert out["gate"].eq(-0.375).all()
        close(out["gate_t_share_y"] + out["rv_share_y"], torch.ones(len(x)))
        close(out["gate_t_over_rv_h"], 0.375 * t.norm(dim=-1) / rv.norm(dim=-1))
    if query or direct:
        values["t"] = t
        close(out["tac_finger0_mass_h"], pt[..., :8].sum(-1).mean(1))
    for key in ("gate_t_share_y", "gate", "gate_t_rms"):
        assert out[key].isfinite().all() if direct else out[key].isnan().all()
    for key in ("cos_q_t", "t_share_q_pre"):
        assert out[key].isfinite().all() if query else out[key].isnan().all()
    for key in ("t_rms", "tac_entropy", "tac_time_center_h"):
        assert out[key].isfinite().all() if query or direct else out[key].isnan().all()
    for name, v in values.items():
        close(out[name + "_rms_h"], v.square().mean(-1).sqrt())
        close(out[name + "_rms"], v.square().mean((1, 2)).sqrt())
        close(out[name + "_l2"], v.flatten(1).norm(dim=-1))
    close(out["cos_q_q_pre"], nn.functional.cosine_similarity(q.flatten(1), q_pre.flatten(1)))
    close(out["evidence_over_h"], evidence.flatten(1).norm(dim=1) / h.flatten(1).norm(dim=1))
    entropy = -(pv * pv.log()).sum(-1)
    close(out["vid_eff_tokens_h"], entropy.exp().mean(1))
    close(out["vid_entropy"], entropy.mean((1, 2)))
    close(out["vid_time0_mass_h"], (pv[..., :16] + pv[..., 32:48]).sum(-1).mean(1))
    close(out["vid_adj_tv"], pv.diff(dim=2).abs().sum(-1).mean((1, 2)) / 2)


def test_inference_mode_input_site_and_zero_evidence(net):
    args = fixture(net, site="input", zero=True, b=1)
    with torch.inference_mode():
        out = features.probe(*args)
    assert out["read_after_block1"].item() == 0
    for key in ("evidence_l2", "evidence_rms_h", "evidence_over_h", "cos_evidence_h",
                "evidence_share_injected", "evidence_slot_rel"):
        assert out[key].isnan().all()
    assert out["fm_mse"].isfinite().all()
    close(out["h_rms"], out["injected_rms"])


def test_failure_cleanup_and_validation(net):
    model, forward, x, tau, c, target = fixture(net)
    args = (x, tau, c, target)
    initial = hooks(model)

    def fail(_, args):
        raise RuntimeError("native exception")

    handle = model["casr"].norm_q.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="native exception"):
            features.probe(model, forward, *args)
    finally:
        handle.remove()
    assert hooks(model) == initial

    def twice(x, tau, global_cond):
        forward(x, tau, global_cond)
        return forward(x, tau, global_cond)

    with pytest.raises(ValueError, match="repeated"):
        features.probe(model, twice, *args)
    with pytest.raises(ValueError, match="incomplete"):
        features.probe(model, lambda x, tau, global_cond: x, *args)
    with pytest.raises(ValueError, match="flow time"):
        features.probe(model, forward, x, tau + 1., c, target)
    with pytest.raises(ValueError, match="target"):
        features.probe(model, forward, x, tau, c, target * float("nan"))
    with pytest.raises(ValueError, match="FP32"):
        features.probe(model, forward, x.double(), tau, c, target)
    with pytest.raises(ValueError, match="cond"):
        features.probe(model, forward, x, tau, c[:, :9], target)
    model["casr"].train()
    with pytest.raises(ValueError, match="eval mode"):
        features.probe(model, forward, *args)
    assert hooks(model) == initial


def test_attention_reductions_have_known_limits():
    out = {}
    weights = torch.full((1, 8, 16, 64), 1 / 64)
    features._attention(out, "vid", weights)
    for key, expected in (("entropy", math.log(64)), ("eff_tokens", 64),
                          ("space_cond_eff", 16), ("space_tv_across_time", 0),
                          ("top4", 4 / 64), ("hhi", 1 / 64), ("cam0_time0_mass", .25),
                          ("slot_js", 0), ("head_js", 0), ("slot_tv", 0)):
        assert out["vid_" + key].item() == pytest.approx(expected, rel=1e-6, abs=1e-6)
    # Two distinct one-hot positions with identical distributions across heads.
    address = torch.arange(16) % 2 * 48
    sharp = nn.functional.one_hot(address, 64).float().expand(1, 8, 16, 64)
    features._attention(out, "vid", sharp)
    assert out["vid_space_tv_across_time"].isnan().all()
    for key, expected in (("eff_tokens", 1), ("top1", 1), ("slot_tv", .5),
                          ("adj_tv", 1), ("slot_js", math.log(2)), ("head_js", 0)):
        assert out["vid_" + key].item() == pytest.approx(expected, abs=1e-6)


def test_analysis_full_grid_native_and_matched_subset(net, tmp_path):
    import csv
    import json

    import numpy as np

    from diagnostics.hybrid_audit.features import analyze

    windows = tmp_path / "windows.csv"
    windows.write_text("row,split,episode,t,phase,gradient\n"
                       "0,val,1,1,early,1\n1,val,1,2,late,0\n"
                       "2,val,2,1,early,1\n3,train,3,2,late,1\n")
    n = 4
    grid = torch.tensor(analyze.TAU).repeat_interleave(n)
    runs = {}
    argv = ["--windows", str(windows), "--task", "synthetic", "--seed", "1", "--prefix", "b_"]
    for i, mode in enumerate(FUSION_MODES):
        model, forward, noise, _, c, target = fixture(net, mode=mode, b=len(grid))
        x = torch.lerp(noise, noise + target, grid[:, None, None])
        result = features.probe(model, forward, x, grid, c, target)
        runs[mode] = {k: v.numpy().reshape(len(analyze.TAU), n, *v.shape[1:])
                      for k, v in result.items()}
        saved = {}
        for k, value in runs[mode].items():
            a = value if i % 2 else value.swapaxes(0, 1)
            saved["b_" + k] = a if i < 2 else a.reshape(n * 5, *a.shape[2:])
        path = tmp_path / (mode + ".npz")
        np.savez(path, **saved, other=np.array(1), tau=analyze.TAU, rows=np.arange(n),
                 replay=np.empty((0, 16, 8)))
        if mode == "hybrid":
            ready = tmp_path / "ready.json"
            ready.write_text(json.dumps(dict(task="synthetic",
                                            files={"windows.csv": analyze._digest(windows)})))
            receipt = dict(task="synthetic", role="features", key="hybrid_s1", n=n,
                           sha256=analyze._digest(path), tau=analyze.TAU, precision="highest",
                           smoke=False, ready=analyze._digest(ready))
            path.with_suffix(".json").write_text(json.dumps(receipt))
        argv += ["--run", mode, str(path)]
    out = tmp_path / "report"
    analyze.main([*argv, "--out", str(out)])
    with (out / "fields.csv").open() as stream:
        fields = {r["key"]: r for r in csv.DictReader(stream)}
    assert len(fields) == 159 and fields["evidence_over_h"]["shape"] == "[B]"
    assert fields["evidence_over_h_h"]["shape"] == "[B,16]"
    with (out / "summary.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["tau"] == "0.5" and row["phase"] == "ALL" and row["split"] == "val"]
    lookup = {(r["mode"], r["minus"], r["subset"], r["metric"]): r for r in rows}
    diff = runs["hybrid"]["fm_mse"][2] - runs["parallel"]["fm_mse"][2]
    pair = lookup["hybrid", "parallel", "all", "fm_mse"]
    assert float(pair["window_mean"]) == pytest.approx(diff[:3].mean())
    assert float(pair["episode_mean"]) == pytest.approx((diff[:2].mean() + diff[2]) / 2)
    assert pair["valid_windows"] == "3" and pair["valid_episodes"] == "2"
    sub = lookup["hybrid", "parallel", "C_matched", "fm_mse"]
    assert float(sub["window_mean"]) == pytest.approx(diff[[0, 2]].mean())
    assert sub["valid_windows"] == "2"
    absent = lookup["vision", "", "all", "t_rms"]
    assert absent["valid_windows"] == "0" and absent["episode_mean"] == ""
    with np.load(out / "horizons.npz", allow_pickle=False) as h:
        ix = list(h["metrics"]).index("fm_mse_h")
        expected = runs["query"]["fm_mse_h"][2, :3].mean(0)
        group = int(lookup["query", "", "all", "fm_mse"]["group_id"])
        np.testing.assert_allclose(h["window_mean"][group, ix], expected, rtol=1e-6)
    with pytest.raises(FileExistsError):
        analyze.summarize(windows, runs, "synthetic", 1, out)
    with pytest.raises(ValueError, match="fusion"):
        analyze.canonical(runs["hybrid"], n, "vision")
    with pytest.raises(ValueError, match="tau"):
        analyze.canonical({**runs["vision"], "flow_tau": grid.numpy()[:-1]}, n, "vision")
    with pytest.raises(ValueError, match="fm_mse_h"):
        analyze.canonical({**runs["vision"], "fm_mse_h": runs["vision"]["fm_mse_h"] + 1}, n, "vision")

    with pytest.raises(ValueError, match="receipt"):
        analyze.main([*argv, "--seed", "0", "--out", str(tmp_path / "bad-identity")])
    np.savez(tmp_path / "vision.npz", b_flow_tau=grid.numpy(), rows=np.arange(n)+1, tau=analyze.TAU)
    with pytest.raises(ValueError, match="native B rows"):
        analyze.main([*argv, "--out", str(tmp_path / "bad-rows")])

    # The master's real NPZ layout includes rows, tau and a separate replay.
    task = tmp_path / "shared" / "draw"
    task.mkdir(parents=True)
    (task / "windows.csv").write_bytes(windows.read_bytes())
    dest = tmp_path / "B_features" / "primary" / "draw"
    dest.mkdir(parents=True)
    for seed in range(3):
        for mode, cols in runs.items():
            np.savez(dest / f"{mode}_s{seed}.npz", **cols, rows=np.arange(n), tau=analyze.TAU,
                     replay=np.zeros((16, 16, 8), dtype="f"))
    audited = tmp_path / "audit"
    analyze.main(["--root", str(tmp_path), "--tasks", "draw", "--out", str(audited)])
    checks = json.loads((audited / "checks.json").read_text())["jobs"]
    assert len(checks) == 12 and all(row["val_C"] == 2 for row in checks)
    with (audited / "overview.csv").open() as stream:
        selected = [r for r in csv.DictReader(stream)
                    if (r["mode"], r["minus"], r["split"], r["subset"], r["phase"], r["tau"],
                        r["average"]) == ("hybrid", "parallel", "val", "all", "ALL", "ALL", "window_mean")]
    assert len(selected) == 3
    diffs = runs["hybrid"]["fm_mse"][:, :3] - runs["parallel"]["fm_mse"][:, :3]
    assert float(selected[0]["fm_mse"]) == pytest.approx(diffs.mean(), abs=1e-7)
    with np.load(audited / "draw_s0.npz") as h:
        i = int(selected[0]["group_id"])
        j = list(h["curves"]).index("fm_mse_h")
        assert (h["valid_windows_h"][i, j] == 3).all()
        assert h["window_mean_h"][i, j].mean() == pytest.approx(diffs.mean(), abs=1e-6)
    inconsistent = dict(runs["hybrid"], y_l2=runs["hybrid"]["y_l2"] + 1)
    with pytest.raises(ValueError, match="rms_from_l2"):
        analyze.verify_identities(inconsistent, "hybrid")
