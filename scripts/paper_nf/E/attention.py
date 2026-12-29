"""CPU-only, post hoc verification of all three native NF SDPA reads."""
from __future__ import annotations

import numpy as np

from scripts.adaptive_plan import require, sha
from .evidence import BRANCHES, OUTPUTS, PACKAGE, TICKS, packets, verified, verify

# Only the independent FP64 softmax and value product have a rounding allowance.
# Inputs, outputs, raw gates and the adjacent native FP32 additions are exact.
ATOL = RTOL = 5e-5


def heads(value):
    """[flow, token, 512] -> [flow, head, token, 64], as in _Attention.forward."""
    return value.astype(np.float64).reshape(*value.shape[:2], 8, 64).transpose(0, 2, 1, 3)


def attention(q, k, v, actual):
    """The pinned SDPA has no token mask, explicit scale, dropout or output projection."""
    q, k, v, actual = map(heads, (q, k, v, actual))
    logits = (q @ k.swapaxes(-2, -1)) / np.sqrt(q.shape[-1])
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    predicted = weights @ v
    error = np.abs(predicted - actual)
    bound = ATOL + RTOL * np.abs(actual)
    require(np.all(np.isfinite(weights)) and np.max(abs(weights.sum(-1) - 1)) < 1e-12,
            "invalid attention distribution")
    require(np.all(error <= bound), f"SDPA mismatch: max abs {error.max():.6g}, "
                                    f"max fraction of bound {(error / bound).max():.6g}")
    axes = (1, 2, 3)
    stats = dict(max_abs=error.max(axes), rmse=np.sqrt((error ** 2).mean(axes)),
                 max_bound_fraction=(error / bound).max(axes))
    return weights, stats


def validate_trace(x, record, archived):
    """Check native action-to-query and history-to-residual wiring before analysis."""
    specs = dict(tau=(20,), gates=(20, 16, 3), x=(20, 16, 512), y=(20, 16, 512),
                 query_input=(20, 16, 512), valid=(20,))
    for name, size in BRANCHES.items():
        for suffix in ("q", "k", "v", "out"):
            specs[f"{name}_{suffix}"] = (20, size if suffix in ("k", "v") else 16, 512)
    require(set(specs) == set(x), "incomplete or extra trace fields")
    for name, shape in specs.items():
        dtype = np.bool_ if name == "valid" else np.float32
        require(x[name].dtype == dtype and x[name].shape == shape and np.isfinite(x[name]).all(),
                "trace shape, precision or finite check: " + name)
    verify(dict(archived, gates=x["gates"]), OUTPUTS, record["outputs"])
    require(np.allclose(x["tau"], np.arange(20) / 20, rtol=0, atol=1e-7), "flow clock")
    gates = x["gates"]
    require(np.all(gates[..., 0] == -1) and np.all((gates[..., 1:] >= 0) & (gates[..., 1:] <= 1)),
            "NF has no direct gate")
    require(np.array_equal(x["query_input"], x["x"] + gates[..., 1:2] * x["touch_out"]),
            "query correction mismatch")
    valid = x["valid"][:, None, None]
    require(np.all(valid == (record["t"] > 0)), "history validity")
    delta = np.where(valid, gates[..., 2:3] * x["history_out"], np.float32(0))
    require(np.array_equal(x["y"], x["current_out"] + delta), "masked history addition mismatch")


def reconstruct(x, record, archived):
    validate_trace(x, record, archived)
    weights, checks = {}, {}
    for branch in BRANCHES:
        w, checks[branch] = attention(*(x[f"{branch}_{s}"] for s in ("q", "k", "v", "out")))
        # A zero-length history uses a placeholder; its softmax is never evidence.
        if branch == "history":
            require(x["valid"].all(), "no unmasked past to display")
        weights[branch] = w
    return weights, checks


def cases(inputs, projections, probe):
    """Verify provenance, response copies and masks before yielding any figure data."""
    require((projections / "READY").is_file(), "incomplete extraction")
    for scene in TICKS:
        folder = inputs / str(scene)
        traces = projections / str(scene)
        src = verified(folder, "NF packets")
        meta = verified(traces, "NF projections")
        require(scene == meta["scene"] and meta["packets_sha256"] == sha(folder / "manifest.json")
                and all(meta[k] == v for k, v in src.items() if k not in ("kind", "files"))
                and meta["device"] == "NVIDIA H200" and meta["precision"] == "high"
                and meta["torch"] == "2.7.0+cu126" and meta["package_sha256"] == PACKAGE
                and meta["probe_sha256"] == sha(probe), "different source or deployment")
        for record, (_, archived) in zip(meta["requests"], packets(folder, src), strict=True):
            name = f't{record["t"]:03}.npz'
            require(name in meta["files"], "unsigned projections")
            with np.load(traces / name, allow_pickle=False) as z:
                x = dict(z)
            weights, checks = reconstruct(x, record, archived)
            yield meta, record, x["tau"], x["gates"], weights, checks
