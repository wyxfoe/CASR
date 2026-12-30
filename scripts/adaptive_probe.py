"""Read-only FM diagnostics on a preselected, paired training batch.

Call probe(model, features, cond, x1, noise, tau, ids=ids, step=step,
initial=initial) on the same normalized targets, states and noise at each
PROBE_STEPS entry. Capture initial once after keyed initialization, before
loading any resume state. The caller owns window selection and JSON storage.

Gradients are of the mean standardized velocity MSE. Parameter directions
use the gradient of that batch mean. Per-window and per-action diagnostics
multiply activation gradients by B to remove the batch divisor. The action
index on a readout gradient refers to a readout position, not a separate
single-target loss. A second route means a query correction except in DPX,
where it is a direct residual inside the masked history term.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math

import torch

from tacloop.adaptive_readout import AdaptiveReadout

PROBE_STEPS = (0, 250, 1000, 4000, 8000)


def capture_initial(model):
    """A detached CPU snapshot of trainable weights, independent of state_dict views."""
    return {name: p.detach().to("cpu", copy=True)
            for name, p in model.named_parameters() if p.requires_grad}


def _digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@contextmanager
def _diagnostic_mode(model, read, device):
    states = [(module, module.training) for module in model.modules()]
    precision = torch.get_float32_matmul_precision()
    previous = read.observer
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.inference_mode(False), \
            torch.enable_grad(), torch.autocast(device.type, enabled=False):
        try:
            model.eval()
            read.observer = None
            torch.set_float32_matmul_precision("high")
            yield
        finally:
            torch.set_float32_matmul_precision(precision)
            read.observer = previous
            for module, flag in states:
                module.training = flag


def _vjp(output, inputs, cotangent=None, *, optional=False):
    grads = torch.autograd.grad(output, tuple(inputs.values()), cotangent,
                                retain_graph=True, allow_unused=optional)
    return {name: g for name, g in zip(inputs, grads) if g is not None}


def _ratio(num, den):
    # Undefined angles and ratios remain null in strict JSON, including step 0.
    q = (num / den.clamp_min(torch.finfo(den.dtype).tiny)).cpu()
    valid = (den > 0).cpu()
    if not q.ndim:
        return q.item() if valid else None
    return [value if ok else None for value, ok in zip(q.flatten().tolist(),
                                                       valid.flatten().tolist())]


def _geometry(full, parts, *, keep=0):
    """Compare only vectors in one common space. All sums are checked against AD."""
    def flat(t):
        return t.double().flatten(start_dim=keep)

    f = flat(full)
    vectors = {k: flat(v) for k, v in parts.items()}
    norm = lambda a: a.norm(dim=-1)
    dot = lambda a, b: (a * b).sum(-1)
    fixed = sum((v for k, v in vectors.items() if not k.startswith("gate_")), torch.zeros_like(f))
    gate = sum((v for k, v in vectors.items() if k.startswith("gate_")), torch.zeros_like(f))
    lengths = {k: norm(v) for k, v in vectors.items()}
    scale = sum(lengths.values())
    error = norm(f - (fixed + gate))
    values = dict(**lengths, fixed=norm(fixed), gate=norm(gate), full=norm(f),
                  add_error_l2=error, add_error_rel=error / scale.clamp_min(1e-30))
    result = {k: v.tolist() for k, v in values.items()}
    if "direct" in vectors and "second" in vectors:
        d, s = vectors["direct"], vectors["second"]
        nd, ns = lengths["direct"], lengths["second"]
        total = d + s
        result.update(
            dot=dot(d, s).tolist(), direct_over_second=_ratio(nd, ns),
            cos=_ratio(dot(d, s), nd * ns),
            sum_cos_second=_ratio(dot(total, s), norm(total) * ns),
            sum_cos_direct=_ratio(dot(total, d), norm(total) * nd),
            full_cos_second=_ratio(dot(f, s), norm(f) * ns),
            full_cos_direct=_ratio(dot(f, d), norm(f) * nd),
        )
    if any(k.startswith("gate_") for k in vectors):
        result["fixed_cos_full"] = _ratio(dot(fixed, f), norm(fixed) * norm(f))
    return result


def _activation_space(full, parts, *, slots):
    """Activation gradients use per-window losses for row and action summaries."""
    b = full.size(0)
    out = {"batch": _geometry(full, parts)}
    full = b * full
    parts = {k: b * v for k, v in parts.items()}
    out["window"] = _geometry(full, parts, keep=1)
    if slots:
        # Flatten (batch, action) for geometry and restore both axes, including nulls.
        per_slot = _geometry(full.flatten(0, 1),
                             {k: v.flatten(0, 1) for k, v in parts.items()}, keep=1)
        out["action"] = {k: [v[i:i+16] for i in range(0, len(v), 16)]
                         for k, v in per_slot.items()}
    return out


def _parameter_space(prefix, full, routes):
    names = [k for k in full if k.startswith(prefix + ".")]

    def vector(grads):
        return torch.cat([grads[k].flatten() for k in names])

    return _geometry(vector(full), {k: vector(v) for k, v in routes.items() if names[0] in v})


def _gradients(read, obs, loss, pre_q):
    # h_read excludes the outer residual. The ordinary X -> history edge is
    # retained separately from the X -> tactile attention -> history edge.
    inputs = {k: obs[k] for k in ("h_read", "m0", "x")}
    if "z" in obs:
        inputs["z"] = obs["z"]
    params = dict(read.named_parameters())
    taps = {k: obs[k] for k in ("q", "y", "a", "u", "route_f", "route_q",
                                "gf", "gq", "gh", "z_summary") if k in obs}
    full = _vjp(loss, {**inputs, **params, **taps})
    base_x = _vjp(obs["q"], {"pre": pre_q}, full["q"])["pre"]
    base = _vjp((obs["x"], obs["c"]), {k: inputs[k] for k in ("h_read", "m0")},
                (base_x, full["y"]))
    base["x"] = base_x
    routes = {"base": base}
    for key, edge, module in (("direct", "route_f", "attn_f"),
                              ("second", "route_q", "attn_f" if read.shared else "attn_q")):
        if edge in obs:
            weights = {k: p for k, p in params.items()
                       if k.startswith((module + ".", "norm_z."))}
            routes[key] = _vjp(obs[edge], {**inputs, **weights}, full[edge])

    if not read.static:
        gate_inputs = {k: obs[k] for k in ("h_read", "m0", "z", "z_summary") if k in obs}
        for k in ("gf", "gq", "gh"):
            if k in obs:
                routes["gate_" + k[-1]] = _vjp(obs[k], gate_inputs, full[k], optional=True)
        if "z" in routes["gate_h"]:
            raise RuntimeError("history gate depends on touch")

    def pieces(key):
        return {k: v[key] for k, v in routes.items() if key in v}

    result = {k: _activation_space(full[k], pieces(k), slots=k in ("x", "h_read"))
              for k in inputs}
    if "z_summary" in obs:
        result["z_summary"] = _activation_space(full["z_summary"], pieces("z_summary"), slots=False)
    if "z" in obs:
        result["norm_z"] = _parameter_space("norm_z", full, routes)
    if read.shared:
        result["shared_a"] = _activation_space(
            full["a"], {"direct": full["route_f"], "second": full["route_q"]}, slots=True
        )
    for name in ("attn_f", "attn_q"):
        if hasattr(read, name):
            # Separate dictionaries prevent comparison across unrelated weights.
            result[name] = {k: _parameter_space(name + "." + k, full, routes)
                            for k in ("q", "k", "v")}
            result[name]["qkv"] = _parameter_space(name, full, routes)
    result["edge_l2"] = {k: (full[k] * len(obs["h"])).norm(dim=-1).tolist()
                         for k in ("route_f", "route_q", "gf", "gq", "gh") if k in full}
    sizes = {k: p.numel() for k, p in params.items()}
    norms = torch.stack([full[k].norm() for k in params]).tolist()
    result["readout"] = dict(
        connected_numel=sum(sizes.values()),
        nonzero_elements=int(torch.stack([full[k].count_nonzero() for k in params]).sum()),
        nonzero_tensor_numel=sum(n for n, v in zip(sizes.values(), norms) if v > 0),
        parameter_l2=dict(zip(params, norms)),
    )
    return result


def _gate_stats(gate):
    values = gate.flatten().cpu()
    if values.numel() == 0:
        return {"n": 0}
    q = torch.quantile(values, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95]))
    return dict(n=values.numel(), mean=values.mean().item(), std=values.std(unbiased=False).item(),
                p05=q[0].item(), p25=q[1].item(), p50=q[2].item(), p75=q[3].item(), p95=q[4].item(),
                le_005=int((values <= 0.05).sum()), ge_095=int((values >= 0.95).sum()))


@torch.no_grad()
def _forward_record(obs, mode):
    valid = obs["valid"]
    mask = valid[:, None, None]
    gates = {}
    for name in ("gf", "gq", "gh"):
        if name in obs:
            g = obs[name].squeeze(-1)
            active = g if name == "gf" else g[valid]
            gates[name] = dict(values=g.tolist(), all=_gate_stats(g), active=_gate_stats(active))
    terms = {k: obs[k] for k in ("h", "x", "c", "a", "f", "u", "q", "y", "delta") if k in obs}
    terms["r_valid"] = mask * obs["r"]
    terms["history_visual"] = obs["gh"] * terms["r_valid"]
    if "gf" in obs:
        terms["direct"] = obs["gf"] * obs["f"]
    if "gq" in obs:
        weighted = obs["gq"] * obs["u"]
        if mode == "DPX":
            terms["extra_direct"] = mask * obs["gh"] * weighted
        else:
            terms["query_correction"] = weighted
    return gates, {k: v.norm(dim=-1).tolist() for k, v in terms.items()}


@torch.no_grad()
def _updates(model, initial):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if initial.keys() != params.keys():
        raise ValueError("initial parameter names disagree with model")
    data = {}
    for k, p in params.items():
        if initial[k].shape != p.shape:
            raise ValueError(f"initial shape mismatch for {k}")
        p0 = initial[k].cpu()
        start = p0.norm().item()
        change = (p.detach().cpu() - p0).norm().item()
        data[k] = dict(initial=start, change=change, relative=change / start if start else None)
    return dict(change_l2=math.sqrt(math.fsum(v["change"]**2 for v in data.values())),
                parameter_l2=data)


def _features(features, mode, b, device):
    # Preserve the native cache dtypes up to the policy's own conversion.
    required = {"current", "length"}
    if mode not in ("NH", "D_CUR"):
        required.add("past")
    if mode != "V":
        required.add("touch")
    if mode not in ("V", "NF"):
        required.add("instant")
    if not required.issubset(features):
        raise ValueError(f"missing features {sorted(required - features.keys())}")
    out = {}
    for k in sorted(required):
        v = features[k].detach().to(device)
        if v.shape[0] != b:
            raise ValueError(f"wrong feature batch size for {k}")
        if v.is_inference():
            v = v.clone()
        if k in ("current", "touch"):
            v.requires_grad_(True)
        out[k] = v
    if out["length"].shape != (b,) or out["length"].dtype != torch.long:
        raise ValueError("expected int64 history length [B]")
    return out


def probe(model, features, cond, x1, noise, tau, *, velocity_fn=None, ids=None,
          step=None, initial=None):
    """Return a JSON-ready record for one velocity call, without writing .grad.

    features is the native frozen cache batch, cond and x1 are normalized
    FP32 tensors, noise is a preselected FP32 tensor shaped like x1. tau can
    be a scalar (recommended for parameter directions) or [B]. Optional ids
    are (episode, t) rows. A mixed-tau batch yields a mixed parameter gradient.
    """
    if velocity_fn is None:
        from adaptive_policy import velocity as velocity_fn

    read, = (m for m in model.modules() if isinstance(m, AdaptiveReadout))
    device = next(read.parameters()).device
    b = len(x1)
    if (not b or x1.shape != (b, 16, 8) or noise.shape != x1.shape
            or cond.ndim != 2 or cond.shape[0] != b or cond.size(1) not in (8, 9)):
        raise ValueError("expected normalized [B,8/9] condition and [B,16,8] target/noise")
    if any(v.dtype != torch.float32 for v in (x1, noise, cond)):
        raise ValueError("expected FP32 condition, target and noise")
    if ids is not None:
        ids = torch.as_tensor(ids)
        if ids.shape != (b, 2) or ids.is_floating_point():
            raise ValueError("expected integer [B,2] episode and decision t")
    with _diagnostic_mode(model, read, device):
        # D_CUR shares the D readout but its input contract excludes saved history.
        mode = "D_CUR" if getattr(model, "mode", None) == "D_CUR" else read.mode
        data = _features(features, mode, b, device)
        cond, x1, noise = (v.detach().to(device).clone() for v in (cond, x1, noise))
        tau = torch.as_tensor(tau, dtype=torch.float32, device=device).detach().clone()
        if tau.ndim == 0:
            tau = tau.expand(b)
        if tau.shape != (b,) or not ((tau >= 0) & (tau <= 1)).all():
            raise ValueError("tau must be scalar or [B] in [0,1]")
        xt = torch.lerp(noise, x1, tau[:, None, None]).requires_grad_(True)
        obs, pre = {}, []
        handle = read.norm_q.register_forward_pre_hook(lambda _, args: pre.append(args[0]))
        try:
            flow = velocity_fn(model, data, observer=obs)
            v = flow(xt, tau, global_cond=cond)
        finally:
            handle.remove()
        if len(pre) != 1 or not obs or v.shape != x1.shape:
            raise RuntimeError("expected a single observed read and a [B,16,8] velocity")
        if any(t.dtype != torch.float32 for t in (v, obs["h"], obs["delta"], obs["m0"])):
            raise RuntimeError("probe requires FP32 policy execution")
        if not torch.equal(obs["valid"], data["length"] > 0):
            raise RuntimeError("policy history mask disagrees with length")
        sq = (v - (x1 - noise)).square()
        loss = sq.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite probe loss")

        gates, norms = _forward_record(obs, read.mode)
        gradients = _gradients(read, obs, loss, pre[0])
        record = dict(
            schema="adaptive_probe_v1", mode=getattr(model,"mode",read.mode), step=None if step is None else int(step),
            precision="fp32_matmul_high", batch=b,
            ids=None if ids is None else ids.tolist(), length=data["length"].tolist(),
            tau=tau.tolist(), action_index=list(range(16)),
            sha256={k: _digest(t) for k, t in dict(data, cond=cond, x1=x1, noise=noise, tau=tau).items()},
            loss=loss.item(), mse_per_action=sq.detach().mean(-1).tolist(),
            second_route=("extra_direct" if read.mode == "DPX" else "query" if read.correction else None),
            gates=gates, norms=norms, gradients=gradients,
        )
        if initial is not None:
            record["updates"] = _updates(model, initial)
        # Refuse a nonfinite gradient or update before emitting a partial record.
        json.dumps(record, allow_nan=False)
        return record


run_probe = probe
