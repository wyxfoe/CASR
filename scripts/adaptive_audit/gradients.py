"""Geometric consistency tests for FM probe records. No backward pass or model import."""
from __future__ import annotations

import math

import numpy as np

from .core import check
from .rollouts import gate_names

ROUTES = {"base", "direct", "second", "gate_h", "gate_q", "gate_f"}
LENGTHS = ROUTES | {"fixed", "gate", "full", "add_error_l2"}
ANGLES = {"cos", "sum_cos_direct", "sum_cos_second", "full_cos_direct", "full_cos_second"}


def spaces(mode):
    shared = mode in ("SS", "SD")
    tactile = set()
    if mode not in ("V", "NF"):
        tactile.add("direct")
    if mode not in ("V", "D"):
        tactile.add("second")
    gate = set() if mode in ("SS", "IS") else {"gate_"+g[-1] for g in gate_names(mode)}
    common = {"base"} | tactile
    result = dict(h_read=common if mode == "POS" else common | gate, m0=common | gate, x=common)
    if tactile:
        result["z"] = tactile | (gate-{"gate_h"})
        result["norm_z"] = tactile
        if gate:
            result["z_summary"] = gate-{"gate_h"}
    if shared:
        result["shared_a"] = tactile
    if "direct" in tactile:
        result["attn_f"] = tactile if shared else {"direct"}
    if "second" in tactile and not shared:
        result["attn_q"] = {"second"}
    return result


def close(x, y, label, rtol=1e-6):
    check(math.isclose(x, y, rel_tol=rtol, abs_tol=1e-20), "probe "+label)


def direction(g, name, numerator, denominator):
    if denominator == 0:
        check(g[name] is None, "undefined "+name+" should be null")
    else:
        close(g[name], numerator / denominator, name)


def geometry(g, routes):
    """Validate a single vector space, including undefined angles at initialization."""
    check(g.keys() & ROUTES == routes, "wrong gradient routes")
    for field in routes | {"fixed", "gate", "full", "add_error_l2", "add_error_rel"}:
        check(g[field] >= 0 and math.isfinite(g[field]), "invalid gradient norm")
    scale = sum(g[r] for r in routes)
    close(g["add_error_rel"], g["add_error_l2"]/max(scale, 1e-30), "gradient residual")
    for name, subset in (("gate", {r for r in routes if r.startswith("gate_")}),
                         ("fixed", {r for r in routes if not r.startswith("gate_")})):
        lengths = [g[r] for r in subset]
        bound = sum(lengths)
        tolerance = 1e-9 * bound + 1e-20
        check(2*max(lengths, default=0)-bound-tolerance <= g[name] <= bound+tolerance,
              "impossible "+name+" gradient")
    tol = g["add_error_l2"] + scale*1e-9 + 1e-20
    check(abs(g["fixed"]-g["gate"])-tol <= g["full"] <= g["fixed"]+g["gate"]+tol,
          "impossible total gradient")
    dual = {"direct", "second"} <= routes
    if not dual:
        check(not (g.keys() & (ANGLES | {"dot", "direct_over_second"})), "cross-space comparison")
        return {}
    d, s, dot = g["direct"], g["second"], g["dot"]
    check(abs(dot) <= d*s*(1+1e-9), "gradient dot product out of bounds")
    direction(g, "cos", dot, d*s)
    direction(g, "direct_over_second", d, s)
    total = math.sqrt(max(0., d*d+s*s+2*dot))
    if "base" not in routes:
        close(g["fixed"], total, "fixed gradient from dot")
    projections = {}
    for name, length in (("direct", d), ("second", s)):
        direction(g, "sum_cos_"+name, dot+length**2, total*length)
        value = g["full_cos_"+name]
        check(value is None if not g["full"]*length else abs(value) <= 1+1e-9,
              "undefined full gradient direction")
        if g["gate"] == 0 and g["full"]*length and "base" not in routes:
            check(abs(value*g["full"] - (dot+length**2)/length) <= tol,
                  "full gradient projection")
        projections["fixed_pair_opposes_"+name] = None if not total*length else dot+length**2 < 0
    return projections


def gradient_rows(record, key):
    mode = key["mode"]
    g = record["gradients"]
    expected = spaces(mode)
    check(g.keys() == expected.keys() | {"readout", "edge_l2"}, "gradient spaces")
    read = g["readout"]
    check(0 <= read["nonzero_elements"] <= read["nonzero_tensor_numel"] <= read["connected_numel"],
          "readout counts")
    norms = read["parameter_l2"]
    check(all(v >= 0 for v in norms.values()), "readout parameter norm")
    for name, routes in expected.items():
        value = g[name]
        if name.startswith("attn_"):
            check(set(value) == {"q", "k", "v", "qkv"}, "missing projection")
            for p in "qkv":
                geometry(value[p], routes)
            batch = value["qkv"]
            for k in LENGTHS & batch.keys():
                close(batch[k], math.hypot(*(value[p][k] for p in "qkv")), "qkv "+k)
            if "dot" in batch:
                check(abs(batch["dot"]-sum(value[p]["dot"] for p in "qkv")) <=
                      1e-8*batch["direct"]*batch["second"]+1e-20, "qkv dot")
        elif name == "norm_z":
            batch = value
        else:
            batch = value["batch"]
            for level, shape in (("window", (8,)), ("action", (8, 16))):
                if level == "action" and name not in ("h_read", "x", "shared_a"):
                    continue
                # Per-window adjoints remove the divisor of eight. Orthogonal slices concatenate.
                for k in LENGTHS & batch.keys():
                    parts = np.asarray(value[level][k], float)
                    check(parts.shape == shape and np.all(parts >= 0), "bad gradient slices")
                    close(np.linalg.norm(parts)/8, batch[k], name+" "+level+" "+k)
                if "dot" in batch:
                    dot = np.asarray(value[level]["dot"], float)
                    check(dot.shape == shape and abs(dot.sum()/64 - batch["dot"]) <=
                          1e-8*batch["direct"]*batch["second"]+1e-20, "slice dot")
        if name.startswith("attn_") or name == "norm_z":
            magnitudes = [n for k, n in norms.items() if k.startswith(name+".")]
            check(len(magnitudes) == (2 if name == "norm_z" else 6), "projection weights")
            close(batch["full"], math.hypot(*magnitudes), name+" full vs parameters", rtol=2e-5)
        if key["step"] == 0:
            check(batch["full"] == 0, "upstream signal before output initialization")
        derived = geometry(batch, routes)
        yield dict(**key, space=name, **batch, **derived)
