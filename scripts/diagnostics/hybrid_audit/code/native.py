"""Observe unchanged native CPU forwards, autograd edges and midpoint calls."""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

if __package__:
    from . import formula as ref
    from .records import EXTERNAL, FR_TASKS, ROOT, TM_TASKS, array_sha, require
else:
    import formula as ref
    from records import EXTERNAL, FR_TASKS, ROOT, TM_TASKS, array_sha, require

# The original factory resolves this sibling relative to the primary checkout.
# A separate worktree is deeper. Supply the verified dependency on the import path.
sys.path.append(str(EXTERNAL))
from openvitac_fm import loss, sample
from openvitac_readout import build_readout
from scripts.eval_policy import window_seed
from train_casr_crossed import bind, factorial_loss
from train_tacmind import noise as tm_noise, project as tm_project


def scalar(tensor):
    return float(tensor.detach().item())


def size(tensor):
    return None if tensor is None else scalar(tensor.detach().double().norm())


def maxerr(x, y):
    require(x.shape == y.shape, "different shapes in comparison")
    return scalar((x.detach() - y.detach()).abs().max())


def relative(x, y):
    return size(x.detach() - y.detach()) / max(size(y), 1e-25)


def exact(x, y, label):
    require(x.dtype == y.dtype and torch.equal(x, y), f"{label} max abs {maxerr(x, y)}")


def strict_model(weights, info):
    arm, task = info["arm"], info["task"]
    torch.random.default_generator.manual_seed(info["seed"])
    model = build_readout(arm, 36 if task in TM_TASKS else 32, "cpu")
    net, casr = model["net"], model["casr"]
    require(module_path(net) == EXTERNAL / "roboverse_learn/il/utils/models/flow_net.py"
            and module_path(casr) == ROOT / "tacloop/casr.py"
            and module_path(model["memory"]) == ROOT / "tacloop/video_memory.py", "actual model source")
    require(not torch.count_nonzero(casr.out.weight) and not torch.count_nonzero(casr.out.bias)
            and casr.tac_gate.item() == 1 and size(net.out_proj.weight) > 0
            and all(size(b.ada_ln[-1].weight) > 0 for b in net.transformer_blocks),
            "factory initialization changed")
    require(casr.fusion == arm and casr.uses_tactile_query == (arm in ("hybrid", "query"))
            and casr.uses_tactile_residual == (arm in ("hybrid", "parallel"))
            and "casr.fusion" not in weights and casr.heads == 8 and casr.dim == 512
            and len(net.transformer_blocks) == 4, "non-persistent route or architecture")
    require(all(m.p == 0 for m in model.modules() if isinstance(m, torch.nn.Dropout))
            and all(b.attn.attn_drop == 0 for b in net.transformer_blocks), "nonzero dropout")
    require(sum(p.numel() for p in model.parameters()) == info["params"]
            == (23151625 if task in TM_TASKS else 23149577), "parameter count")
    result = model.load_state_dict(weights, strict=True)
    require(not result.missing_keys and not result.unexpected_keys, "strict state keys")
    model.eval()
    require(all(not m.training for m in model.modules()), "eval required")
    verify_state(model, weights, finite=True)
    require(size(casr.out.weight) > 0 and all(size(b.ada_ln[-1].weight) > 0
            for b in net.transformer_blocks) and size(net.out_proj.weight) > 0, "inactive output weights")
    info.update(strict_keys=len(weights), gate=scalar(casr.tac_gate), dropout=casr.drop.p,
                casr_out_l2=size(casr.out.weight), external_out_l2=size(net.out_proj.weight),
                gate_shape=list(casr.tac_gate.shape))
    return model


def module_path(module):
    from pathlib import Path
    return Path(inspect.getfile(type(module))).resolve()


def verify_state(model, weights, finite=False):
    current = model.state_dict()
    require(current.keys() == weights.keys(), "state keys")
    for key, value in current.items():
        require(value.device.type == "cpu" and value.dtype == weights[key].dtype
                and torch.equal(value, weights[key]), f"state changed {key}")
        if finite:
            require(torch.isfinite(value).all(), f"non-finite {key}")
    require(all(p.grad is None for p in model.parameters()), "parameter grad field populated")


def inputs(e, norm):
    c, y, video, touch = (torch.from_numpy(a).float() for a in (e.cond, e.target, e.video, e.touch))
    c = (c - norm["cm"]) / norm["cs"]
    x1 = (y - norm["ym"]) / norm["ys"]
    for value, raw, m, s in ((c, e.cond, "cm", "cs"), (x1, e.target, "ym", "ys")):
        np.testing.assert_array_equal(value.numpy(), (raw - e.norm[m]) / e.norm[s])
    if e.task == "crossed":
        # Native quartet at the noise origin. No cross-device archive comparison.
        shape = (1, 1, 33, 16, 8)
        z = torch.randn(shape, generator=torch.Generator().manual_seed(0))[0, :, 0]
        latent = z.expand(4, -1, -1).contiguous()
        return c, x1, video, touch, latent, torch.zeros(4), None
    draws, flows, times = [], [], []
    for episode, t in e.ids.tolist():
        key = (f"ep{episode:03d}", t) if e.task in FR_TASKS else (e.task, episode, t)
        g = torch.Generator().manual_seed(window_seed(0, key, "flow"))
        flows.append(torch.randn((16, 8), generator=g))
        times.append(torch.rand((), generator=g))
        row = []
        for draw in range(4):
            g = torch.Generator().manual_seed(window_seed(draw, key, "sample"))
            row.append(torch.randn((16, 8), generator=g))
            if e.task in TM_TASKS:
                exact(row[-1], tm_noise(draw, *key), "TacMind sampler seed")
        draws.append(torch.stack(row))
    return c, x1, video, touch, torch.stack(flows), torch.stack(times), torch.stack(draws, dim=1)


def velocity(model, task, video, touch):
    # Same native expressions as the archived trainers, without their case loops.
    mem = (tm_project(model["memory"], video) if task in TM_TASKS
           else model["memory"].project(video.float()))
    return mem, bind(model, "block1", touch, mem)


class SDPAObserver(TorchFunctionMode):
    """Log references to actual native activations. Always return the original output."""

    def __init__(self):
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        output = func(*args, **kw)
        if func is F.scaled_dot_product_attention:
            require(len(args) == 3 and kw.get("attn_mask") is None and not kw.get("dropout_p", 0)
                    and not kw.get("is_causal", False) and kw.get("scale") is None,
                    "unexpected SDPA options")
            self.calls.append((*args, output))
        return output


@contextmanager
def watch(model):
    cache, drops, handles = {}, [], []
    casr, net = model["casr"], model["net"]

    def capture(name, source):
        def hook(module, args, output):
            require(name not in cache, f"repeated {name}")
            cache[name] = output if source is None else args[source]
        return hook

    def drop(module, args, output):
        require(output is args[0], "dropout changed the normal tensor")
        drops.append(args[0])

    taps = ((net.input_proj, "xt", 0), (net.transformer_blocks[0], "h", None),
            (net.transformer_blocks[1], "following", 0), (casr, "casr_h", 0),
            (casr, "out", None), (casr.norm_h, "hn", None), (casr.norm_z, "zn", None),
            (casr.norm_m, "mn", None), (casr.norm_q, "qi", 0), (casr.norm_q, "q", None),
            (casr.norm_out, "y", 0), (casr.out, "before_out", 0), (net, "v", None))
    try:
        for module, name, source in taps:
            handles.append(module.register_forward_hook(capture(name, source)))
        handles.append(casr.drop.register_forward_hook(drop))
        with SDPAObserver() as observer:
            yield cache, drops, observer.calls
    finally:
        for handle in handles:
            handle.remove()


def compare_field(weights, arm, c, z, mem, noise, x1, tau, obs, drops, calls, value, paired):
    require([k.shape[-2] for _, k, _, _ in calls] == [16, 16, 64, 16, 16, 16], "read placement")
    require(obs["h"] is obs["casr_h"], "block 1 output must feed CASR")
    exact(obs["following"], obs["h"] + obs["out"], "outer residual")
    require(len(drops) == 1 + int(arm in ("query", "hybrid")) + int(arm in ("parallel", "hybrid")),
            "dropout call count")
    if arm == "hybrid":
        require(drops[0] is drops[1], "Hybrid must share the same tactile read")
    touch, video = (ref.merge(calls[i][3]) for i in (1, 2))
    if arm != "vision":
        exact(drops[0], touch, "touch before dropout")
    # First hold the primitive fixed to catch logic errors independently of rounding.
    _, expected = ref.read(weights, arm, obs["h"], z, mem, explicit=False)
    for key, actual in {**obs, "touch": touch, "video": video}.items():
        if key in expected:
            exact(actual, expected[key], key)
    for i, key in ((1, "tqkv"), (2, "vqkv")):
        for actual, tensor in zip(calls[i][:3], expected[key]):
            exact(actual, tensor, key)
    same = ref.velocity(weights, arm, obs["xt"], tau, c, z, mem, explicit=False)
    exact(same, obs["v"], "complete functional velocity")
    exact(ref.fm_value(same, x1, noise, paired), value, "native objective")
    # Then replace SDPA only in the independent calculation with explicit softmax.
    errors = {}
    for i, name in ((1, "touch"), (2, "video")):
        q, k, v, output = calls[i]
        manual, a = ref.explicit_attention(q, k, v)
        require(a.shape == (len(c), 8, 16, k.shape[2]) and (a >= 0).all(), "attention dimensions")
        errors[name + "_row_sum_max"] = scalar((a.sum(-1) - 1).abs().max())
        errors[name + "_attention_rel"] = relative(manual, output)
        errors[name + "_attention_max"] = maxerr(manual, output)
        require(errors[name + "_row_sum_max"] <= 1e-6 and errors[name + "_attention_rel"] < 2e-5,
                f"{name} attention")
    manual, stages = ref.read(weights, arm, obs["h"], z, mem)
    xt = (1 - tau[:, None, None]) * noise + tau[:, None, None] * x1
    prediction = ref.velocity(weights, arm, xt, tau, c, z, mem)
    objective = ref.fm_value(prediction, x1, noise, paired)
    errors.update(xt_max=maxerr(obs["xt"], xt), casr_max=maxerr(manual, obs["out"]),
                  casr_rel=relative(manual, obs["out"]), velocity_max=maxerr(prediction, obs["v"]),
                  velocity_rel=relative(prediction, obs["v"]), loss=scalar(value),
                  loss_manual=scalar(objective), loss_delta=maxerr(value, objective),
                  drop_calls=len(drops), residual_max=maxerr(obs["h"] + manual, obs["following"]),
                  y_max=maxerr(stages["y"], obs["y"]), exact_sdpa=True)
    require(errors["xt_max"] < 1e-6 and errors["casr_rel"] < 1e-4
            and errors["velocity_rel"] < 1e-4 and errors["loss_delta"] <= 1e-5 * (1 + scalar(value)),
            f"functional formula {errors}")
    return errors


def check_gradients(model, arm, value, c, x1, z, video, mem, tau, noise, obs, calls):
    query, direct = arm in ("query", "hybrid"), arm in ("parallel", "hybrid")
    gate = model["casr"].tac_gate
    params = dict(model.named_parameters())
    edges = dict(c=c, x1=x1, z=z, video=video, mem=mem, tau=tau, noise=noise,
                 xt=obs["xt"], h=obs["h"], qi=obs["qi"], y=obs["y"],
                 touch=calls[1][3], video_read=calls[2][3], v=obs["v"])
    nodes = {**edges, **params}
    grads = dict(zip(nodes, torch.autograd.grad(value, tuple(nodes.values()),
                                                retain_graph=True, allow_unused=True)))
    # Compute a vector-Jacobian product with the actual upstream loss gradient.
    # This does not change any input, disable any branch, or run another forward.
    qz, qgate = torch.autograd.grad(obs["qi"], (z, gate), grads["qi"], allow_unused=True,
                                   retain_graph=True)
    require((qz is not None) == query and qgate is None, "query dependency")
    unused = {n for n in params if grads[n] is None}
    expected = set() if direct else {"casr.tac_gate"}
    if arm == "vision":
        expected |= {f"casr.{m}.{p}" for m in ("norm_z", "q_act", "k_tac", "v_tac")
                     for p in ("weight", "bias")}
    require(unused == expected, f"unexpected unused parameters {unused ^ expected}")
    for name, grad in grads.items():
        if grad is not None:
            require(torch.isfinite(grad).all(), f"nonfinite gradient {name}")
    for name in edges:
        if arm == "vision" and name in ("touch", "z"):
            require(grads[name] is None, f"vision connected to {name}")
        else:
            require(size(grads[name]) > 0, f"inactive {name}")
    for part in ("casr.q_vid", "casr.k_vid", "casr.v_vid", "casr.out", "memory.proj",
                 "net.input_proj", "net.out_proj", "net.cond_embed"):
        require(size(grads[part + ".weight"]) > 0, part)
    if arm != "vision":
        for part in ("q_act", "k_tac", "v_tac"):
            require(size(grads["casr." + part + ".weight"]) > 0, part)
    for name in ("cam_emb", "time_emb", "pos_emb"):
        require(size(grads["memory." + name]) > 0, f"memory {name}")
    exact(ref.merge(grads["video_read"]), grads["y"], "video additive path")
    gg = grads["casr.tac_gate"]
    gdirect = gate.detach() * grads["y"] if direct else None
    if direct:
        expected_gate = (grads["y"] * ref.merge(calls[1][3].detach())).sum()
        require(size(gg) > 0, "gate is disconnected or flat")
        torch.testing.assert_close(gg.squeeze(), expected_gate, rtol=1e-5, atol=1e-9)
        dz = torch.autograd.grad(calls[1][3], z, ref.heads(gdirect))[0]
        require(size(dz) > 0, "direct input gradient")
    else:
        expected_gate = dz = None
        require(gg is None and scalar(gate) == 1., "unused gate changed")
    if query:
        require(size(qz) > 0, "flat query read")
    error = None
    if arm != "vision":
        gh = sum(v for v in (grads["qi"] if query else None, gdirect) if v is not None)
        exact(ref.merge(grads["touch"]), gh, "gradient of shared touch")
        expected_z = sum(v for v in (qz, dz) if v is not None)
        error = relative(expected_z, grads["z"])
        require(error < 2e-5, f"query and direct input VJPs do not add up {error}")
    return dict(unused=sorted(unused), unused_numel=sum(params[k].numel() for k in unused),
                gate_grad=None if gg is None else scalar(gg),
                gate_expected=None if expected_gate is None else scalar(expected_gate),
                query_z_l2=size(qz), direct_z_l2=size(dz), z_vjp_rel=error,
                query_ch_l2=size(grads["qi"]) if query else None, direct_ch_l2=size(gdirect),
                norms={k: size(g) for k, g in grads.items()})


def field_test(model, weights, e, packed):
    c, x1, video, z, noise, tau = (x.detach().requires_grad_() for x in packed[:6])
    mem, flow = velocity(model, e.task, video, z)
    exact(mem, ref.project(weights, video), "trainable video projection and addresses")
    paired = len(c) if e.task == "crossed" else 0
    arm = model["casr"].fusion
    with watch(model) as (obs, drops, calls):
        value = (factorial_loss(flow, c, x1, noise, tau, paired) if paired
                 else loss(flow, c, x1, noise, tau))
    require(not model["net"].transformer_blocks[0]._forward_hooks, "residual hook leak")
    with torch.no_grad():
        errors = compare_field(weights, arm, c, z, mem, noise, x1, tau, obs, drops, calls, value, paired)
        # A second, entirely unobserved call must return the same CPU velocity.
        exact(flow(obs["xt"], tau, global_cond=c), obs["v"], "unobserved native velocity")
    grads = check_gradients(model, arm, value, c, x1, z, video, mem, tau, noise, obs, calls)
    return dict(errors=errors, grads=grads, tau=tau.detach().tolist(),
                flow_noise_sha256=array_sha(noise.detach().numpy()), paired=paired)


@torch.inference_mode()
def midpoint_test(model, e, packed, norm, archived):
    c, _, video, z, noise, _, draws = packed
    _, flow = velocity(model, e.task, video, z)
    if draws is None:
        draws = noise[None]
    c0, grid = c, torch.linspace(0, 1, 11)
    stats, hits = [], []
    handle = model["casr"].register_forward_hook(lambda *_: hits.append(1))
    try:
        for draw, eps in enumerate(draws):
            calls = []

            def record(x, t, global_cond):
                require(global_cond is c0, "condition changed during integration")
                v = flow(x, t, global_cond=global_cond)
                calls.append((x, t, v))
                return v

            result = sample(record, c, eps, 10)
            require(len(calls) == 20 and len(hits) == 20 * (draw + 1), "solver/read count")
            x = eps
            for i in range(10):
                t, dt = grid[i], grid[i + 1] - grid[i]
                a, ta, va = calls[2 * i]
                b, tb, vb = calls[2 * i + 1]
                exact(a, x, "solver state")
                exact(ta, t.expand(len(c)), "solver start time")
                exact(b, x + (dt * .5) * va, "solver midpoint")
                exact(tb, (t + dt * .5).expand(len(c)), "solver midpoint time")
                x = x + dt * vb
            exact(result, x, "solver endpoint")
            raw = (result * norm["ys"] + norm["ym"]).numpy()
            require(np.isfinite(raw).all(), "invalid decoded actions")
            row = dict(draw=draw, calls=len(calls), noise_sha256=array_sha(eps.numpy()),
                       cpu_raw_sha256=array_sha(raw))
            if archived is not None:
                delta = raw.astype("d") - archived[draw].astype("d")
                require(np.isfinite(delta).all(), "invalid archived actions")
                row.update(joint_max_mrad=(np.abs(delta[..., :7]).max((1, 2)) * 1000).tolist(),
                           joint_rmse_mrad=(np.mean(delta[..., :7] ** 2, axis=(1, 2)) ** .5 * 1000).tolist(),
                           grip_max=np.abs(delta[..., 7]).max(1).tolist())
            stats.append(row)
    finally:
        handle.remove()
    require(not model["net"].transformer_blocks[0]._forward_hooks, "solver leaked hooks")
    return stats
