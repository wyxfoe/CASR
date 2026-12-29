"""Lossless trace compaction and immediate, per-plan native SDPA checks."""
from __future__ import annotations

import numpy as np

from scripts.adaptive_plan import require
from scripts.paper_nf.E.attention import attention
from scripts.paper_nf.E.evidence import BRANCHES, OUTPUTS, fingerprint, verify
from .schedule import MODES

MIN_MASS = 1e-12


def branches(mode):
    require(mode in MODES, "unexpected readout")
    return {k: n for k, n in BRANCHES.items() if mode != "V" or k != "touch"}


def response(actual, expected, record):
    """Check all 16 targets and all calls/gates, including the unexecuted suffix."""
    verify(expected, OUTPUTS, record["outputs"])
    hashes = {k: fingerprint(actual[k]) for k in OUTPUTS}
    verify(actual, OUTPUTS, hashes)
    status = "exact" if hashes == record["outputs"] else "replay_mismatch"
    errors = {}
    for k in OUTPUTS:
        delta = np.abs(actual[k].astype(np.float64) - expected[k])
        n = record["executed"]
        errors[k] = dict(exact=hashes[k] == record["outputs"][k], max_abs=float(delta.max()),
                         issued_max_abs=float(delta[..., :n, :].max()))
        if k == "gates":
            errors[k]["max_abs_by_gate"] = dict(zip(("gf", "gq", "gh"), delta.max((0, 1)).tolist()))
    return dict(status=status, actual_sha256=hashes, differences=errors)


def compact(raw, reply, mode, n):
    """Slice only action positions. Keep every K/V token and never round projections."""
    require(1 <= n <= 4, "executed prefix")
    data = {k: reply[k] for k in OUTPUTS}
    for k, x in raw.items():
        if k.endswith(("_k", "_v")):
            require(x.shape[0] == 20, "incomplete K/V")
            # Integer view distinguishes +0 and -0. Only bitwise identical calls may broadcast.
            bits = np.ascontiguousarray(x).view(np.uint32)
            data[k] = x[:1] if (bits == bits[:1]).all() else x
        elif k in ("tau", "valid", "instant_out"):
            data[k] = x
        else:
            require(x.shape == (20, 16, 512), "wrong action axis " + k)
            data[k] = x[:, :n]
    validate(data, mode, n)
    return data


def validate(x, mode, n):
    require(1 <= n <= 4, "invalid number of issued actions")
    action = (20, n, 512)
    shapes = dict(tau=(20,), valid=(20,), query_input=action, x=action, y=action,
                  **{k: shape for k, (_, shape) in OUTPUTS.items()})
    if mode == "D":
        shapes.update(instant_out=(20, 512), f=action)
    for branch, size in branches(mode).items():
        for suffix in ("q", "out", "k", "v"):
            name = f"{branch}_{suffix}"
            if suffix in ("k", "v"):
                require(name in x and len(x[name]) in (1, 20), "K/V calls " + name)
                shapes[name] = (len(x[name]), size, 512)
            else:
                shapes[name] = action
    require(set(x) == set(shapes), "unexpected trace fields")
    for k, shape in shapes.items():
        dtype = np.bool_ if k == "valid" else np.float32
        require(x[k].shape == shape and x[k].dtype == dtype and np.isfinite(x[k]).all(),
                "trace shape, precision or finite check " + k)
    require(np.allclose(x["tau"], np.arange(20) / 20, rtol=0, atol=1e-7), "flow clock")
    require(x["valid"].all(), "masked history")
    for i, active in enumerate((mode == "D", mode == "NF", True)):
        values = x["gates"][..., i]
        require(np.all((values >= 0) & (values <= 1) if active else values == -1), "gate order")
    g = x["gates"][:, :n]
    query = x["x"]
    residual = x["current_out"]
    if mode == "NF":
        query = query + g[..., 1:2] * x["touch_out"]
    if mode == "D":
        require(np.array_equal(x["f"], x["touch_out"] + x["instant_out"][:, None]), "direct F")
        residual = residual + g[..., :1] * x["f"]
    require(np.array_equal(query, x["query_input"]), "query correction")
    require(np.array_equal(residual + g[..., 2:] * x["history_out"], x["y"]), "history residual")


def distributions(weights, gates, tau):
    """Camera-major, temporal slot, row and column. Preserve the joint distribution."""
    joint = weights["history"].reshape(*weights["history"].shape[:-1], 2, 2, 4, 4)
    mass = joint.sum((-2, -1))
    valid = mass > MIN_MASS
    conditional = np.divide(joint, mass[..., None, None], out=np.full_like(joint, np.nan),
                            where=valid[..., None, None])
    return dict(weights, mass=mass, conditional=conditional, conditional_valid=valid,
                gates=gates, tau=tau)


def read_maps(data, mode, n):
    """After the actual plan, run the existing E FP64 reconstruction on the issued prefix."""
    weights, errors = {}, {}
    for branch in branches(mode):
        weights[branch], stats = attention(*(data[f"{branch}_{k}"] for k in ("q", "k", "v", "out")))
        errors[branch] = {k: float(v.max()) for k, v in stats.items()}
    return distributions(weights, data["gates"][:, :n], data["tau"]), errors
