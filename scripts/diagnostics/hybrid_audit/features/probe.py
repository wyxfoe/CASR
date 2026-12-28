"""Observe a single native FM velocity call, without changing its inputs or outputs.

Every column is FP32 on x.device. Suffix _h preserves the 16 action positions.
Other feature norms and dot products flatten all 16 positions within each window.
L2 ratios equal RMS ratios for these equal-width features. Zero-vector comparisons
and inactive routes are NaN. Attention is summarized per head before averaging.
See analyze.py for the field definitions and the phase / tau grouping contract.
"""

from contextlib import ExitStack
from math import log, sqrt

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


def _require(ok, message):
    if not ok:
        raise ValueError("CASR feature probe: " + message)


def _tensor(value, shape, device, label):
    _require(isinstance(value, torch.Tensor) and value.shape == shape
             and value.dtype == torch.float32 and value.device == device,
             f"expected FP32 {label} {tuple(shape)} on {device}")


class _AttentionCalls(TorchFunctionMode):
    """Tap the functional SDPA results, which are not nn.Module hook sites.

    The mode is thread local. Dispatch each operation unchanged exactly once,
    including when a caller already has a torch function mode active.
    """

    def __init__(self):
        super().__init__()
        self.inside = False
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if self.inside and func is F.scaled_dot_product_attention:
            _require(len(args) == 3 and not kwargs, "expected native unmasked SDPA")
            self.calls.append((*args, result))
        return result


def _capture(net, casr, forward, x, tau, cond):
    seen, drops = {}, []
    attention = _AttentionCalls()

    def enter(_, args, kwargs):
        _require(not attention.inside and "casr" not in seen, "repeated CASR call")
        _require(len(args) == 3 and not kwargs, "expected native CASR(h, z, mem)")
        attention.inside = True

    def observe(name):
        def hook(module, args, result):
            if name == "drop":
                _require(result is args[0], "dropout changed the native evaluation input")
                drops.append(result)
                return
            _require(name not in seen, f"repeated {name} call")
            seen[name] = (args[0], result)
            if name == "casr":
                attention.inside = False
        return hook

    layers = {name: getattr(casr, name) for name in (
        "norm_h", "norm_z", "norm_m", "norm_q", "norm_out", "q_act", "k_tac", "v_tac",
        "q_vid", "k_vid", "v_vid", "drop", "ff", "out")}
    layers.update(casr=casr, net=net, input_proj=net.input_proj,
                  time_embed=net.time_embed, cond_embed=net.cond_embed,
                  block1=net.transformer_blocks[0], block2=net.transformer_blocks[1],
                  out_proj=net.out_proj)
    # The native bind() installs its additive hook inside forward, after ours.
    with ExitStack() as stack:
        stack.callback(casr.register_forward_pre_hook(enter, with_kwargs=True).remove)
        for name, layer in layers.items():
            stack.callback(layer.register_forward_hook(observe(name)).remove)
        with attention:
            velocity = forward(x, tau, global_cond=cond)
    missing = set(layers) - {"drop"} - seen.keys()
    _require(not missing and len(attention.calls) == 2, f"incomplete trace, missing {sorted(missing)}")
    _require(seen["input_proj"][0] is x and seen["time_embed"][0] is tau
             and seen["cond_embed"][0] is cond and seen["net"][1] is velocity
             and seen["out_proj"][1] is velocity, "bound input or velocity differs from the native net")
    return seen, drops, attention.calls, velocity


def _read(call, names, seen, x, length, checks):
    """Actual SDPA read and its distribution from the exact Q/K sent to SDPA."""
    b = len(x)
    q, k, v, read = call
    for name, projected, n in zip(names, (q, k, v), (16, length, length)):
        src = seen[name][1]
        _tensor(src, (b, n, 512), x.device, name)
        expected = src.reshape(b, n, 8, 64).transpose(1, 2)
        _require(projected.is_set_to(expected), f"SDPA changed {name} or its head layout")
    _tensor(read, (b, 8, 16, 64), x.device, names[0] + " SDPA")
    # Match CASR._mha(return_attn=True) in FP32. The second product only
    # checks agreement. The observed SDPA outputs supply T and R_v.
    weights = ((q @ k.transpose(-1, -2)) / sqrt(64)).softmax(-1)
    checks[names[0] + " attention mass"] = ((weights.sum(-1) - 1).abs() < 1e-6).all()
    check_read = weights @ v
    scale = v.abs().amax((-2, -1), keepdim=True).clamp_min(1)
    checks[names[0] + " SDPA agreement"] = ((check_read - read).abs() <= 1e-4 * scale).all()
    return read.transpose(1, 2).reshape(b, 16, 512), weights


def _features(seen, drops, calls, x, gate, query, direct, checks):
    b = len(x)
    h, hn = seen["norm_h"]
    q_pre, q = seen["norm_q"]
    y, yn = seen["norm_out"]
    y_ff, evidence = seen["out"]
    ff = seen["ff"][1]
    _tensor(seen["norm_z"][0], (b, 16, 512), x.device, "tactile tokens")
    _tensor(seen["norm_m"][0], (b, 64, 512), x.device, "video memory")
    _require(h is seen["casr"][0], "norm_h input differs from CASR input")
    for name, src in (("q_act", "norm_h"), ("q_vid", "norm_q"),
                      ("k_tac", "norm_z"), ("v_tac", "norm_z"), ("k_vid", "norm_m"),
                      ("v_vid", "norm_m"), ("ff", "norm_out")):
        _require(seen[name][0] is seen[src][1], f"unexpected input for {name}")
    _require(evidence is seen["casr"][1], "CASR output differs from evidence")
    at_block1 = h is seen["block1"][1]
    _require(at_block1 != (h is seen["input_proj"][1]), "unrecognized evidence injection site")
    injected = seen["block2" if at_block1 else "block1"][0]
    t, tactile = _read(calls[0], ("q_act", "k_tac", "v_tac"), seen, x, 16, checks)
    rv, video = _read(calls[1], ("q_vid", "k_vid", "v_vid"), seen, x, 64, checks)
    _require(len(drops) == int(query) + int(direct) + 1 and drops[-1] is ff,
             "unexpected tactile or FF route")
    if query or direct:
        _require(all(d is drops[0] for d in drops[:-1]), "different tactile reads in one call")
        checks["tactile read"] = (t == drops[0]).all()
    gate_t = gate * t if direct else None
    checks["query sum"] = (q_pre == (hn + t if query else hn)).all()
    checks["direct sum"] = (y == (rv + gate_t if direct else rv)).all()
    checks["FF sum"] = (y_ff == y + ff).all()
    checks["evidence injection"] = (injected == h + evidence).all()
    features = dict(h=h, hn=hn, t=t, q_pre=q_pre, q=q, q_vid=seen["q_vid"][1],
                    rv=rv, gate_t=gate_t, y=y, yn=yn, ff=ff, y_ff=y_ff,
                    evidence=evidence, injected=injected)
    for name, value in features.items():
        if value is not None:
            _tensor(value, (b, 16, 512), x.device, name)
            checks[name] = torch.isfinite(value).all()
    # Vision computes T but discards it. Never export this as live tactile evidence.
    if not (query or direct):
        features["t"] = None
    return features, video, tactile, at_block1


def _ratio(a, b):
    return torch.where(b > 0, a / b, float("nan"))


def _geometry(out, features, query):
    """Frobenius norms, per-position scales, alignment and signed contributions."""
    missing = out["fm_mse"].new_full((len(out["fm_mse"]), 16), float("nan"))
    lengths = {}
    for name, value in features.items():
        per_h = value.norm(dim=-1) if value is not None else missing
        window = per_h.norm(dim=1)
        lengths[name] = (window.masked_fill(window == 0, float("nan")),
                         per_h.masked_fill(per_h == 0, float("nan")))
        out[name + "_l2"] = lengths[name][0]
        out[name + "_rms"] = lengths[name][0] / sqrt(16 * 512)
        out[name + "_rms_h"] = lengths[name][1] / sqrt(512)
        if name in ("hn", "t", "q_pre", "q", "rv", "y", "ff", "evidence"):
            if value is None:
                out[name + "_slot_rel"] = missing[:, 0]
            else:
                centered = value - value.mean(1, keepdim=True)
                out[name + "_slot_rel"] = _ratio(centered.flatten(1).norm(dim=1), window)

    def pair(a, b, *, share=False, by_h=False, active=True):
        # A share is <A,B>/||B||² for a summand A of B. It may be negative or >1.
        left, right = features[a], features[b]
        valid = active and left is not None and right is not None
        dot_h = (left * right).sum(-1) if valid else missing
        for i, dot in enumerate((dot_h.sum(1), dot_h) if by_h else (dot_h.sum(1),)):
            suffix = "_h" if i else ""
            la, lb = lengths[a][i], lengths[b][i]
            ratio = la / lb if valid else dot
            cosine = (dot / (la * lb)).clamp(-1, 1)
            out[f"{a}_over_{b}{suffix}"] = ratio
            out[f"cos_{a}_{b}{suffix}"] = cosine
            if share:
                out[f"{a}_share_{b}{suffix}"] = cosine * ratio

    pair("hn", "h")
    pair("t", "hn", by_h=True)
    pair("t", "q_pre", share=True, active=query)
    pair("q_pre", "hn", by_h=True)
    pair("q", "q_pre", by_h=True)
    pair("q", "hn")
    pair("q", "t", active=query)
    pair("gate_t", "rv", by_h=True)
    pair("gate_t", "y", share=True, by_h=True)
    pair("rv", "y", share=True)
    pair("yn", "y")
    pair("ff", "y", by_h=True)
    pair("ff", "y_ff", share=True)
    pair("evidence", "h", by_h=True)
    pair("evidence", "injected", share=True)


def _entropy(p):
    return -torch.special.xlogy(p, p).sum(-1)


def _tv(p, q):
    return (p - q).abs().sum(-1) * 0.5


def _attention(out, prefix, weights, active=True):
    """Weights are [window, head, action position, memory address]."""
    def put(name, value, by_h=False):
        # Keep windows separate. Nonlinear quantities are computed before
        # reducing heads, except the explicit mixture entropies in JS.
        label = prefix + "_" + name
        row = value.mean(1)
        if not active:
            row = torch.full_like(row, float("nan"))
        out[label] = row.mean(1) if row.ndim == 2 else row
        if by_h:
            out[label + "_h"] = row

    entropy = _entropy(weights)
    center = weights.mean(2, keepdim=True)
    put("entropy", entropy, True)
    put("entropy_norm", entropy / log(weights.shape[-1]))
    put("eff_tokens", entropy.exp(), True)
    put("top1", weights.amax(-1), True)
    put("top4", weights.topk(4, dim=-1).values.sum(-1))
    put("hhi", weights.square().sum(-1))
    put("slot_tv", _tv(weights, center), True)
    put("adj_tv", _tv(weights[:, :, 1:], weights[:, :, :-1]))
    put("first_last_tv", _tv(weights[:, :, 0], weights[:, :, -1]))
    put("slot_js", (_entropy(center.squeeze(2)) - entropy.mean(2)).clamp_min(0))
    put("head_js", (_entropy(weights.mean(1)) - entropy.mean(1)).clamp_min(0).unsqueeze(1))
    if prefix == "vid":
        # VideoMemory.project flattens camera, tubelet, row, column in this order.
        grid = weights.unflatten(-1, (2, 2, 16))
        camera_time = grid.sum(-1)
        time = camera_time.sum(-2)
        camera = camera_time.sum(-1)
        put("cam0_mass", camera[..., 0], True)
        put("time0_mass", time[..., 0], True)
        put("cam0_time0_mass", camera_time[..., 0, 0])
        put("cam_entropy", _entropy(camera))
        put("time_entropy", _entropy(time))
        put("cam_slot_tv", _tv(camera, camera.mean(2, keepdim=True)))
        put("time_slot_tv", _tv(time, time.mean(2, keepdim=True)))
        # H(patch | camera, time) uses the true camera/time mass as weight.
        space_entropy = (entropy - _entropy(camera_time.flatten(-2))).clamp_min(0)
        put("space_cond_entropy", space_entropy, True)
        put("space_cond_eff", space_entropy.exp())
        space = grid.sum(-2).flatten(-2)
        put("cam_space_slot_tv", _tv(space, space.mean(2, keepdim=True)))
        # Compare normalized spatial distributions over the two time slots
        # within each camera. No conditional distribution exists at zero mass.
        conditional = _ratio(grid, camera_time.unsqueeze(-1))
        across = _tv(conditional[..., 0, :], conditional[..., 1, :])
        put("space_tv_across_time", across.mean(-1))
    else:
        # FrozenTactileTokenizer uses finger-major, then latent time.
        grid = weights.unflatten(-1, (2, 8))
        time = grid.sum(-2)
        put("finger0_mass", grid[..., 0, :].sum(-1), True)
        put("time_entropy", _entropy(time))
        put("time_slot_tv", _tv(time, time.mean(2, keepdim=True)))
        put("time_center", (time * torch.arange(8, device=time.device)).sum(-1), True)


@torch.no_grad()
def probe(model, forward, x, tau, cond, target) -> dict[str, torch.Tensor]:
    """Read only a bound native velocity call. No model, cache or noise creation."""
    _require(isinstance(model, nn.ModuleDict) and set(model) == {"casr", "net", "memory"},
             "expected the original casr/net/memory ModuleDict")
    _require(all(not m.training for m in model.modules()), "all modules must be in eval mode")
    net, casr = model["net"], model["casr"]
    mode = casr.fusion
    query, direct = mode in ("query", "hybrid"), mode in ("parallel", "hybrid")
    _require(mode in ("vision", "parallel", "query", "hybrid")
             and casr.uses_tactile_query == query and casr.uses_tactile_residual == direct,
             "invalid fusion or tactile route")
    _require((casr.dim, casr.heads) == (512, 8) and len(net.transformer_blocks) == 4
             and casr.tac_gate.shape == (1,), "unexpected CASR or backbone geometry")
    _require(isinstance(x, torch.Tensor) and x.ndim == 3 and len(x) > 0, "empty or invalid batch")
    b, device = len(x), x.device
    _require(all(p.dtype == torch.float32 and p.device == device for p in model.parameters()),
             "model must be FP32 on the input device")
    _require(not torch.is_autocast_enabled(device.type), "disable autocast for FP32 diagnostics")
    if device.type == "cuda":
        _require(torch.get_float32_matmul_precision() == "highest", "disable TF32 for FP32 diagnostics")
    _require(net.cond_embed.in_features in (32, 35, 36), "expected a 32-, 35- or 36-D condition")
    checks = {}
    for name, value, shape in (("x", x, (b, 16, 8)), ("target", target, (b, 16, 8)),
                               ("tau", tau, (b,)), ("cond", cond, (b, net.cond_embed.in_features))):
        _tensor(value, shape, device, name)
        checks[name] = torch.isfinite(value).all()
    checks["flow time outside [0,1]"] = ((tau >= 0) & (tau <= 1)).all()
    gate = casr.tac_gate.detach().clone()
    seen, drops, calls, velocity = _capture(net, casr, forward, x, tau, cond)
    _tensor(velocity, x.shape, device, "velocity")
    _require(casr.fusion == mode and all(not m.training for m in model.modules()),
             "fusion or eval state changed during forward")
    checks["gate"] = torch.isfinite(gate).all() & (gate == casr.tac_gate).all()
    features, video, tactile, at_block1 = _features(seen, drops, calls, x, gate, query, direct, checks)
    error = (velocity - target).square()
    out = dict(fm_mse=error.mean((1, 2)), fm_mse_h=error.mean(-1),
               fm_joint_mse=error[..., :7].mean((1, 2)), fm_grip_mse=error[..., 7].mean(1),
               flow_tau=tau.detach().clone(), read_after_block1=tau.new_full((b,), int(at_block1)),
               uses_tactile_query=tau.new_full((b,), int(query)),
               uses_tactile_residual=tau.new_full((b,), int(direct)),
               gate=gate.expand(b).clone() if direct else tau.new_full((b,), float("nan")))
    checks["velocity error"] = torch.isfinite(error).all()
    _geometry(out, features, query)
    _attention(out, "vid", video)
    _attention(out, "tac", tactile, active=query or direct)
    _require(all(col.shape in ((b,), (b, 16)) and col.dtype == torch.float32
                 and col.device == device for col in out.values()), "output column contract")
    checks["infinite diagnostic"] = ~torch.cat([v.reshape(b, -1) for v in out.values()], 1).isinf().any()
    # One small synchronization for all scalar validations on a successful call.
    valid = torch.stack(list(checks.values()))
    if not valid.all().item():
        failed = [k for k, ok in zip(checks, valid.tolist()) if not ok]
        raise ValueError("CASR feature probe failed checks: " + ", ".join(failed))
    return {k: value.detach() for k, value in out.items()}
