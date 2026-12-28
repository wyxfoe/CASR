"""Read-only FM gradient probe for the archived single-read CASR policies.

Use probe(model, forward, x, tau, cond, target) with the native bound velocity
function under FP32 eval. No data selection, RNG, optimizer or model construction.
Outputs stay on-device. All numbers are per window, without a 1/batch factor.

fm_mse is the mean squared standardized velocity error over 16 x 8 entries.
fm_joint_mse and fm_grip_mse are means over their own channels (7 and 1).
The total loss and its gradient have weights 7/8 and 1/8. Suffix _h denotes
one output step's loss alone (no 1/16), differentiated through ALL T slots.
Suffix _slot denotes a single T action slot under the entire window loss.
Both axes have length 16. They differ because later blocks mix action slots.

t = shared tactile attention output T. q_act/k_tac/v_tac = individual affine
maps including biases. p = their concatenation, excluding gate and LayerNorm.
For each space and loss (joint/grip/total), query_l2, direct_l2 and sum_l2
are norms of the two branch gradients and their native combined gradient.
dot, cos, neg (cos < 0), ratio (query/direct), cancel (1 - sum_l2 divided
by the sum of the two norms), direct_on_query (dot/query_l2**2) and its
reverse describe alignment and relative effect. For example, direct_on_query
below -1 means the combined gradient opposes the query gradient. jg_*_cos
compares joint with grip for each branch, the sum and both cross-branch pairs
(joint branch named first). Pair diagnostics require two nonzero vectors,
otherwise NaN. Disconnected branches have exactly zero norm. query_active,
direct_active are structural flags. tac_gate is the raw scalar, gate_* is
the signed per-window derivative. x_*_l2 and zn_*_l2 concern x_tau and the
normalized tactile tokens. check_* fields are dimensionless residuals.

These are local derivatives of the FM term at fixed weights and inputs.
They do not recover optimization history, auxiliary terms or policy success.
"""

from __future__ import annotations

import hashlib
import inspect
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn


_PROJ = ("q_act", "k_tac", "v_tac")
_LOSSES = ("joint", "grip", "total")
# Single-read source files in the archived training manifests.
_SOURCES = {
    "CASR": "971b33839d218480aee4a8bf4eab69a4dc5c26d35475c4881ee82e023060fd8b",
    "FlowTransformer": "5051217037c46d512a9c6552b0a36fd1b57d53857b35289c98f14293eb270d5d",
}


def _require(ok, message):
    if not ok:
        raise ValueError("CASR gradients: " + message)


def _check(model, x, tau, cond, target):
    _require(isinstance(model, nn.ModuleDict) and set(model) == {"net", "memory", "casr"},
             "expected the original single-read ModuleDict")
    _require(not torch.is_inference_mode_enabled() and not torch.is_autocast_enabled(x.device.type),
             "disable inference_mode and autocast for FP32 differentiation")
    _require(not any(m.training for m in model.modules()), "model must be in eval mode")
    _require(x.ndim == 3 and len(x) and x.shape[1:] == (16, 8) and target.shape == x.shape
             and tau.shape == (len(x),) and cond.shape in ((len(x), 32), (len(x), 35), (len(x), 36)),
             "unexpected x, target, tau or condition shape")
    _require(all(v.dtype == torch.float32 and v.device == x.device
                 for v in (x, tau, cond, target, *model.parameters())), "expected one FP32 device")
    _require(((tau >= 0) & (tau <= 1)).all(), "tau outside [0, 1]")
    net, c = model["net"], model["casr"]
    for module, name in ((net, "FlowTransformer"), (c, "CASR")):
        cls = type(module)
        _require(cls.__name__ == name and getattr(module.forward, "__func__", None) is cls.forward
                 and hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                 == _SOURCES[name], "unexpected " + name + " implementation")
    _require(len(net.transformer_blocks) == 4 and net.cond_embed.in_features == cond.shape[1]
             and c.dim == 512 and c.heads == 8 and c.tac_gate.shape == (1,)
             and c.fusion in ("query", "parallel", "hybrid", "vision")
             and getattr(c._mha, "__func__", None) is type(c)._mha,
             "changed backbone or CASR")
    _require(type(c.drop) is nn.Dropout and all(m.p == 0 for m in model.modules()
                                                if isinstance(m, nn.Dropout)),
             "expected zero dropout")
    _require(all(type(getattr(c, k)) is nn.Linear and getattr(c, k).bias is not None
                 for k in _PROJ) and len({id(p) for k in _PROJ for p in getattr(c, k).parameters()}) == 6,
             "expected three separate affine maps")
    _require((c.out.weight != 0).any() & (net.out_proj.weight != 0).any(),
             "zero-initialized output projection")
    return net, c


def _observe(model, forward, x, tau, cond, target):
    net, c = _check(model, x, tau, cond, target)
    q = c.fusion in ("query", "hybrid")
    d = c.fusion in ("parallel", "hybrid")
    seen, drops = {}, []

    def watch(module, key):
        def capture(_, args, result):
            if key == "drop":
                _require(result is args[0], "dropout must preserve its input")
                drops.append(result)
                return
            _require(key not in seen, "repeated " + key)
            # Only a fresh intermediate needs a gradient flag if all weights
            # were frozen. Never change parameter flags or the bound observations.
            if key == "norm_z" and not result.requires_grad:
                result.requires_grad_()
            seen[key] = (args, result)
        stack.callback(module.register_forward_hook(capture).remove)

    with ExitStack() as stack:
        for key in (*_PROJ, "norm_h", "norm_z", "norm_q", "norm_m", "norm_out",
                    "q_vid", "ff", "out", "drop"):
            watch(getattr(c, key), key)
        watch(c, "casr")
        for key in ("input_proj", "time_embed", "cond_embed"):
            watch(getattr(net, key), key)
        watch(net.transformer_blocks[0], "block1")
        watch(net.transformer_blocks[1], "block2")
        watch(net, "net")
        v = forward(x, tau, global_cond=cond)

    def inp(k):
        return seen[k][0][0]

    def out(k):
        return seen[k][1]

    _require("casr" in seen and "net" in seen and len(seen["casr"][0]) == 3,
             "expected one native, unmasked CASR call")
    _require(v is out("net") and v.shape == x.shape and v.dtype == torch.float32
             and v.requires_grad and inp("input_proj") is x and inp("time_embed") is tau
             and inp("cond_embed") is cond, "unexpected native velocity or input binding")
    h, z, mem = seen["casr"][0]
    _require(z.shape == (len(x), 16, c.dim) and mem.shape == (len(x), 64, c.dim)
             and z.dtype == mem.dtype == x.dtype and inp("norm_h") is h
             and inp("norm_z") is z and inp("norm_m") is mem
             and inp("q_act") is out("norm_h") and inp("k_tac") is inp("v_tac") is out("norm_z")
             and inp("q_vid") is out("norm_q") and out("casr") is out("out"),
             "changed tactile or visual inputs")
    _require(len(drops) == int(q) + int(d) + 1 and drops[-1] is out("ff"),
             "unexpected tactile or FFN route")
    t = drops[0] if q or d else None
    _require(all(a is t for a in drops[:-1]), "expected one shared tactile readout")
    first = h is out("block1")
    _require(first or h is out("input_proj"), "unexpected CASR injection site")
    with torch.no_grad():
        expected = out("norm_h") + t if q else out("norm_h")
        _require(torch.equal(inp("norm_q"), expected)
                 and torch.equal(inp("out"), out("ff") + inp("norm_out"))
                 and torch.equal(inp("block2" if first else "block1"), h + out("casr")),
                 "changed query or residual addition")
        _require(torch.stack([torch.isfinite(a).all() for a in
                              (x, cond, target, z, mem, v, c.tac_gate, *[out(k) for k in _PROJ])]).all(),
                 "non-finite inputs, projections or velocity")
    nodes = {"x": x, "zn": out("norm_z"), **{k: out(k) for k in _PROJ}}
    if t is not None:
        nodes["t"] = t
    # With the query disabled its LayerNorm input aliases hn. Its gradient
    # includes the q_act path and must never be counted as a query branch.
    if q:
        nodes["query"] = inp("norm_q")
    if d:
        nodes["y"] = inp("norm_out")
    if c.tac_gate.requires_grad:
        nodes["gate"] = c.tac_gate
    return v, nodes, [inp(k).detach() for k in _PROJ]


def _norm(x):
    return torch.linalg.vector_norm(x.flatten(1), dim=1)


def _relative(a, b, c):
    """Triangle-normalized additivity error, including exact zeros."""
    return _norm(a - (b + c)) / (_norm(b) + _norm(c)).clamp_min(torch.finfo(a.dtype).tiny)


def _grad(loss, nodes):
    g = torch.autograd.grad(loss.sum(), tuple(nodes.values()), retain_graph=True, allow_unused=True)
    for key, value in zip(nodes, g):
        live = "y" in nodes if key == "gate" else "t" in nodes if key in (*_PROJ, "zn") else True
        _require((value is not None) == live, "unexpected loss dependency on " + key)
    return dict(zip(nodes, g))


def _paths(g, gate):
    # y is the *input* of norm_out, reused by FFN(norm_out(y)) + y.
    # autograd therefore includes the identity residual in g["y"].
    s = g["t"]
    q = g["query"] if "query" in g else torch.zeros_like(s)
    d = g["y"] * gate if "y" in g else torch.zeros_like(s)
    return q, d, s


def _window(losses, nodes, gate, output):
    """Window VJPs, shared T and the three linear output adjoints."""
    t_grads, projection_grads, residuals = [], [], []
    for name in _LOSSES:
        g = _grad(losses[name], nodes)
        output[f"x_{name}_l2"] = _norm(g["x"])
        output[f"zn_{name}_l2"] = (_norm(g["zn"]) if g["zn"] is not None
                                   else torch.zeros_like(losses[name]).detach())
        output[f"gate_{name}"] = torch.zeros_like(losses[name]).detach()
        if "t" not in nodes:
            continue
        q, d, s = _paths(g, gate)
        t_grads.extend((q, d, s))
        residuals.append(_relative(s, q, d))
        if "y" in g:
            terms = g["y"] * nodes["t"].detach()
            dg = terms.sum((1, 2))
            output[f"gate_{name}"] = dg
            if "gate" in g:
                scale = terms.abs().sum().clamp_min(torch.finfo(gate.dtype).tiny)
                residuals.append(((dg.sum() - g["gate"]).abs() / scale).expand_as(dg))
        # All three vectors come from the native graph. A single active
        # branch already equals the full VJP at every projection.
        both = "query" in g and "y" in g
        total = tuple(g[k] for k in _PROJ)
        for key, upstream in (("query", q), ("y", d)):
            if both:
                branch = torch.autograd.grad(nodes["t"], tuple(nodes[k] for k in _PROJ),
                                             upstream, retain_graph=True)
            elif key in g:
                branch = total
            else:
                branch = tuple(torch.zeros_like(v) for v in total)
            projection_grads.append(branch)
        projection_grads.append(total)
    if not t_grads:
        return None, None
    t = torch.stack(t_grads, 1)
    u = [torch.stack(group, 1) for group in zip(*projection_grads)]
    output["check_t_route"] = torch.stack(residuals).amax(0)
    output["check_projection_route"] = torch.stack(
        [_relative(a[:, 2::3], a[:, 0::3], a[:, 1::3]) for a in u]).amax(0)
    output["check_loss_mix"] = torch.stack(
        [_relative(a[:, 6:], a[:, :3] * (7 / 8), a[:, 3:6] * (1 / 8))
         for a in (t, *u)]).amax(0)
    return t, u


def _horizons(by_step, nodes, gate, t, output):
    """Differentiate each output loss through all 16 action slots."""
    path = {k: nodes[k] for k in ("t", "query", "y") if k in nodes}
    grams, scales = [], []
    accumulated = torch.zeros_like(t[:, :6])
    for j, g in zip(by_step["joint"].unbind(1), by_step["grip"].unbind(1)):
        a = torch.stack([v for loss in (j, g) for v in _paths(_grad(loss, path), gate)], 1)
        accumulated.add_(a)
        scales.append(_norm(a))
        total = a[:, :3] * (7 / 8) + a[:, 3:] * (1 / 8)
        f = torch.cat((a, total), dim=1).flatten(2).double()
        grams.append(f @ f.transpose(1, 2))
    scale = torch.stack(scales).mean(0).clamp_min(torch.finfo(t.dtype).tiny)
    output["check_h_mean"] = _norm(accumulated / 16 - t[:, :6]) / scale
    return torch.stack(grams, 1)


def _param_gram(x, u):
    """Inner products of per-window [dW | db] = U.T @ [X | 1].

    Contract in token space in double precision. No B x 512 x 512 gradient
    tensors, and no cross-sample terms from a batch-reduced parameter VJP.
    """
    x, u = x.double(), u.double()
    kernel = (x @ x.transpose(1, 2)) + 1
    gram = (kernel[:, None] @ u).flatten(2) @ u.flatten(2).transpose(1, 2)
    return (gram + gram.transpose(1, 2)) * 0.5


def _metrics(output, space, gram, suffix=""):
    # Columns of each Gram matrix are (Q,D,Q+D) for joint, grip and total.
    lengths = gram.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    q, d, s = (lengths[..., i::3] for i in range(3))
    dot = gram[..., 0::3, 1::3].diagonal(dim1=-2, dim2=-1)
    valid = (q > 0) & (d > 0)
    cos = (dot / (q * d)).clamp(-1, 1)
    values = dict(query_l2=q, direct_l2=d, sum_l2=s, dot=dot, ratio=q / d, cos=cos,
                  neg=(cos < 0).double(), cancel=(1 - s / (q + d)).clamp(0, 1),
                  direct_on_query=dot / q.square(), query_on_direct=dot / d.square())
    for key, value in values.items():
        if key not in ("query_l2", "direct_l2", "sum_l2", "dot"):
            value = value.masked_fill(~valid, torch.nan)
        for loss, column in zip(_LOSSES, value.float().unbind(-1)):
            output[f"{space}_{loss}_{key}{suffix}"] = column
    for key, j, g in (("query", 0, 3), ("direct", 1, 4), ("sum", 2, 5),
                      ("query_direct", 0, 4), ("direct_query", 1, 3)):
        denom = lengths[..., j] * lengths[..., g]
        value = (gram[..., j, g] / denom).clamp(-1, 1).masked_fill(denom == 0, torch.nan)
        output[f"{space}_jg_{key}_cos{suffix}"] = value.float()


def probe(model, forward, x, tau, cond, target) -> dict[str, torch.Tensor]:
    """Call the supplied native velocity exactly once. See module for columns."""
    with torch.enable_grad():
        # Separate metadata, same FP32 values and storage. No flags or .grad
        # buffers on the caller's tensors are changed.
        x = x.detach().requires_grad_(True)
        v, nodes, inputs = _observe(model, forward, x, tau, cond, target)
        error2 = (v - target.detach()).square()
        parts = {"joint": error2[..., :7], "grip": error2[..., 7:], "total": error2}
        losses = {k: a.mean((1, 2)) for k, a in parts.items()}
        by_step = {k: a.mean(2) for k, a in parts.items()}
        gate = model["casr"].tac_gate.detach()
        output = {"tac_gate": gate.expand(len(x)).clone(),
                  "query_active": x.new_full((len(x),), float("query" in nodes)),
                  "direct_active": x.new_full((len(x),), float("y" in nodes))}
        for name in _LOSSES:
            key = "fm_mse" if name == "total" else f"fm_{name}_mse"
            output[key] = losses[name].detach()
            output[key + "_h"] = by_step[name].detach()
        t, u = _window(losses, nodes, gate, output)
        if t is not None:
            h = _horizons(by_step, nodes, gate, t, output)
            a = t.transpose(1, 2).double()
            slot = a @ a.transpose(-1, -2)
            weights = [_param_gram(z, adj) for z, adj in zip(inputs, u)]
        else:
            # Vision computes then discards T. _grad has checked that all
            # projections and normalized touch have no path to the loss.
            h = slot = x.new_zeros((len(x), 16, 9, 9), dtype=torch.double)
            weights = [h[:, 0]] * 3
            for key in ("t_route", "projection_route", "loss_mix", "h_mean"):
                output["check_" + key] = x.new_zeros(len(x))

    _metrics(output, "t", slot.sum(1))
    _metrics(output, "t", slot, "_slot")
    _metrics(output, "t", h, "_h")
    for key, gram in zip(_PROJ, weights):
        _metrics(output, key, gram)
    _metrics(output, "p", sum(weights))
    checks = {k: v for k, v in output.items() if k.startswith("check_")}
    bad = {k: float(v.max()) for k, v in checks.items()
           if not (v <= (2e-6 if k == "check_t_route" else 5e-4)).all()}
    _require(not bad, f"gradient decomposition failed {bad}")
    _require(all(a.shape in ((len(x),), (len(x), 16)) and not a.requires_grad
                 and a.device == x.device for a in output.values()), "unexpected column contract")
    _require(torch.stack([a.isfinite().all() for a in
                          (h, slot, *weights, *losses.values(), *[v for k, v in output.items()
                           if k.startswith(("gate_", "zn_", "x_"))])]).all(), "non-finite loss or VJP")
    return output
