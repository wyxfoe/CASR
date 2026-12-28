"""Summarize fixed adaptive FM probes, including incomplete development runs.

python scripts/adaptive_probe_report.py --run RUN --out NEW_DIRECTORY
python scripts/adaptive_probe_report.py --run RUN --out NEW_DIRECTORY --verify

Only reads the train plan and planned probe JSONs. Uses NumPy and the standard
library, with no model imports. Progress refers to two sampled training windows
in each demonstration. It supplies no contact, choice, lift or placement labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

STEPS = (0, 250, 1000, 4000, 8000)
TAUS = (0.1, 0.5, 0.9)
MODES = {
    "recog07": ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS"),
    "univtac_grasp_classify": ("V", "D", "Full", "NF"),
    **{t: ("V", "D", "IS", "Full") for t in ("cap", "draw", "dispense", "gauze")},
}
CONTRASTS = {f"{a}-{b}": {a: 1, b: -1} for a, b in [
    ("Full", "DPX"), ("Full", "D"), ("Full", "V"), ("Full", "IS"), ("SD", "SS"),
    ("Full", "SD"), ("IS", "SS"), ("Full", "NH"), ("Full", "NF"), ("Full", "POS")
]}
CONTRASTS["(Full-IS)-(SD-SS)"] = {"Full": 1, "IS": -1, "SD": -1, "SS": 1}
GATES = ("gf", "gq", "gh")
TERMS = ("h", "x", "c", "a", "u", "f", "q", "r_valid", "y", "delta",
         "direct", "history_visual", "query_correction", "extra_direct")
GRAD = ("base", "direct", "second", "gate_f", "gate_q", "gate_h", "gate", "fixed", "full",
        "add_error_l2", "add_error_rel", "direct_over_second", "dot", "cos",
        "sum_cos_second", "sum_cos_direct", "full_cos_second", "full_cos_direct", "fixed_cos_full")
STATS = ("n", "mean", "sd", "min", "p05", "p50", "p95", "max", "low", "high", "saturated_fraction")
EFFECTS = ("tau", "position", "window", "interaction")
KEY = ("task", "mode", "seed", "step")
INDEX = ("episode", "t", "progress")
METRICS = (
    "loss", "change_l2", *TERMS,
    *(f"{gate}_{k}" for gate in GATES for k in ("mean", "sd", "saturated_fraction",
                                                "tau_sd", "position_sd", "window_sd", "progress_shift")),
    *(f"z_{k}" for k in ("direct", "second", "gate", "fixed", "full", "direct_over_second",
                          "cos", "negative_fraction", "reversal_fraction")),
)
TABLES = {
    "coverage": (*KEY, "tau", "status", "reason", "file", "sha256"),
    "windows": (*KEY, "tau", *INDEX, "length", "mse", *GATES, *TERMS),
    "positions": (*KEY, "tau", "progress", "position", "windows", "mse", *GATES, *TERMS,
                  "route_f_l2", "route_q_l2"),
    "gates": (*KEY, "gate", "axis", "value", *INDEX, *STATS),
    "gate_effects": (*KEY, "gate", *STATS, "near_constant", "progress_shift",
                     *(f"{k}_sd" for k in EFFECTS), *(f"{k}_share" for k in EFFECTS)),
    "gradients": (*KEY, "tau", "second_route", "space", "scope", *INDEX, *GRAD),
    "gradient_summary": (*KEY, "second_route", "space", "scope", "progress", "n", *GRAD,
                         "cos_n", "negative", "negative_fraction", "sum_cos_second_n",
                         "reversal", "reversal_fraction", "max_add_error_rel"),
    "readout": (*KEY, "tau", "loss", "connected_numel", "nonzero_tensor_numel",
                "nonzero_elements", "max_add_error_rel"),
    "readout_weights": (*KEY, "tau", "parameter", "gradient_l2"),
    "updates": (*KEY, "parameter", "initial_l2", "change_l2", "relative"),
    "eligibility": (*KEY, "status"),
    "gate_trajectory": ("task", "mode", "seed", "gate", "trained_steps", "n", "near_constant_steps",
                        "near_constant_all_four", "min_range", "max_range", "mean_saturated_fraction"),
    "mode_summary": ("task", "mode", "step", "metric", "n", "seeds", "mean", "min", "max"),
    "models": (*KEY, "status", "taus", "windows", "episodes", "second_route", *METRICS),
    "contrasts": ("task", "seed", "step", "contrast", "status", "reason", *METRICS),
    "contrast_summary": ("task", "step", "contrast", "metric", "n", "seeds", "mean",
                         "min", "max", "positive", "negative", "zero"),
}


def require(test, message):
    if not test:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def plan(run):
    path = run / "control/train_plan.csv"
    default = [(task, mode, seed) for task, modes in MODES.items()
               for seed in range(3) for mode in modes]
    if not path.exists():
        return default, None
    raw = path.read_bytes()
    jobs = [(r["task"], r["mode"], int(r["train_seed"]))
            for r in csv.DictReader(raw.decode("utf8").splitlines())]
    require(jobs and len(jobs) == len(set(jobs)) and set(jobs) <= set(default),
            "unexpected or duplicate logical job in train_plan.csv")
    return jobs, _sha(raw)


def _tau(record):
    t = np.asarray(record["tau"], dtype=float)
    require(t.shape == (record["batch"],), "tau shape")
    for value in TAUS:
        if np.allclose(t, value, rtol=0, atol=1e-6):
            return value
    raise ValueError("mixed or unexpected tau")


def _matrix(values, batch, name):
    a = np.asarray(values, dtype=float)
    require(a.shape == (batch, 16) and np.isfinite(a).all() and np.all(a >= 0), name)
    return a


def _progress(record):
    """Infer the two preselected progress bins by t within each episode."""
    pairs = record["ids"]
    if pairs is None:
        return [(None, None, "unknown")] * record["batch"]
    require(len(pairs) == record["batch"] and all(
        len(p) == 2 and all(type(i) is int and i >= 0 for i in p) for p in pairs
    ), "window ids")
    times = defaultdict(set)
    for ep, t in pairs:
        require(t not in times[ep], "duplicate window")
        times[ep].add(t)
    return [(ep, t, ("1/4" if t == min(times[ep]) else "3/4") if len(times[ep]) == 2
             else "unknown") for ep, t in pairs]


def _signature(record):
    keys = {k: v for k, v in record["sha256"].items() if k != "tau"}
    keys.update(ids=record["ids"], lengths=record["length"])
    return keys


def _different(signatures):
    seen, mismatch = {}, set()
    for signature in signatures:
        for k, v in signature.items():
            if seen.setdefault(k, v) != v:
                mismatch.add(k)
    return sorted(mismatch)


def _spaces(record):
    for name, group in record["gradients"].items():
        if name in ("readout", "edge_l2"):
            continue
        if name in ("attn_f", "attn_q"):
            for proj in ("q", "k", "v", "qkv"):
                yield name + "." + proj, "parameter", group[proj]
        elif name == "norm_z":
            yield name, "parameter", group
        else:
            yield name, "batch", group["batch"]
            yield name, "window", group["window"]


def _check_geometry(space, row, shape):
    for k in ("full", "fixed", "gate", "add_error_rel", "add_error_l2"):
        v = np.asarray(row[k], dtype=float)
        require(v.shape == shape and np.all(np.isfinite(v) & (v >= 0)), space + "." + k)
    for k, v in row.items():
        require(np.shape(v) == shape, space + " shape " + k)
        arr = np.asarray(v, dtype=float)
        if "cos" in k:
            require(np.all(np.isnan(arr) | (np.abs(arr) <= 1.000001)), "cosine outside [-1,1]")
        elif k not in ("dot", "direct_over_second"):
            require(np.isfinite(arr).all() and np.all(arr >= 0), space + " invalid norm")
    if "direct" not in row or "second" not in row:
        require("cos" not in row, space + " invalid angle")
        return
    d, s, dot, cos = (np.asarray(row[k], dtype=float) for k in ("direct", "second", "dot", "cos"))
    ratio = np.asarray(row["direct_over_second"], dtype=float)
    require(np.array_equal(s > 0, np.isfinite(ratio)) and
            np.allclose((ratio * s)[s > 0], d[s > 0], rtol=1e-6, atol=1e-24),
            space + " inconsistent direct/second ratio")
    good = d * s > 0
    require(np.array_equal(good, np.isfinite(cos)) and np.all(np.abs(cos[good]) <= 1.000001)
            and np.allclose(dot[good], (cos * d * s)[good], rtol=1e-6, atol=1e-24),
            space + " inconsistent dot product")
    total = np.sqrt(np.maximum(0., d*d + s*s + 2*dot))
    use = (s > 0) & (total > (d + s) * 1e-5)
    value = np.asarray(row["sum_cos_second"], dtype=float)
    require(np.allclose((value * total * s)[use], (dot + s*s)[use],
                        rtol=1e-5, atol=1e-22), space + " inconsistent reversal")


def _validate(record, mode, step):
    b = record["batch"]
    require(type(b) is int and b > 0 and record["schema"] == "adaptive_probe_v1"
            and record["mode"] == mode and record["step"] in (step, None)
            and record["precision"] == "fp32_matmul_high", "probe identity")
    require(record["action_index"] == list(range(16)), "action positions")
    _progress(record)
    lengths = np.asarray(record["length"])
    require(lengths.shape == (b,) and lengths.dtype.kind in "iu"
            and np.all((lengths >= 0) & (lengths <= 31)), "history lengths")
    digest = record["sha256"]
    need = {"cond", "x1", "noise", "current", "length", "tau"}
    if mode != "NH":
        need.add("past")
    if mode != "V":
        need.add("touch")
    if mode not in ("V", "NF"):
        need.add("instant")
    require(need == set(digest) and all(len(v) == 64 and int(v, 16) >= 0 for v in digest.values()),
            "input hashes")
    for field, dtype in (("length", "<i8"), ("tau", "<f4")):
        require(_sha(np.asarray(record[field], dtype=dtype).tobytes()) == digest[field],
                field + " digest mismatch")
    require(np.isclose(record["loss"], _matrix(record["mse_per_action"], b, "mse").mean(),
                       rtol=2e-5, atol=1e-10), "loss inconsistent with target-slot MSE")
    direct, second = mode not in ("V", "NF"), mode not in ("V", "D")
    expected = "extra_direct" if mode == "DPX" else "query" if second else None
    require(record["second_route"] == expected, "wrong second route")
    gate_names = {"gh"} | ({"gf"} if direct else set()) | ({"gq"} if second else set())
    require(set(record["gates"]) == gate_names, "gate set")
    gates = {}
    for key, gate in record["gates"].items():
        a = gates[key] = _matrix(gate["values"], b, key)
        require(np.all(a <= 1), "gate outside [0,1]")
        if step == 0:
            require(np.all(a == .5), "gate initialization")
        if mode in ("SS", "IS"):
            require(np.ptp(a) == 0, "static gate varies")
        for label, data in (("all", a), ("active", a if key == "gf" else a[lengths > 0])):
            stats = gate[label]
            require(data.size == stats["n"], "gate denominator")
            if data.size:
                # Torch originally compared FP32 gates with FP32 thresholds.
                x = data.astype("f")
                require(np.isclose(stats["mean"], data.mean(), atol=1e-6)
                        and stats["le_005"] == (x <= .05).sum()
                        and stats["ge_095"] == (x >= .95).sum(), "gate summary mismatch")
    norms = {k: _matrix(v, b, k) for k, v in record["norms"].items()}
    required = {"h", "x", "c", "q", "y", "delta", "r_valid", "history_visual"}
    if direct:
        required.update(("a", "f", "direct"))
    if second:
        required.update(("u", "extra_direct" if mode == "DPX" else "query_correction"))
    require(set(norms) == required and np.all(norms["r_valid"][lengths == 0] == 0), "norms or mask")
    if step == 0:
        require(not np.any(norms["delta"]), "delta initialization")
    products = {"history_visual": gates["gh"] * norms["r_valid"]}
    if direct:
        products["direct"] = gates["gf"] * norms["f"]
    if mode == "DPX":
        products["extra_direct"] = gates["gh"] * gates["gq"] * norms["u"] * (lengths > 0)[:, None]
    elif second:
        products["query_correction"] = gates["gq"] * norms["u"]
    for k, v in products.items():
        require(np.allclose(v, norms[k], rtol=2e-5, atol=1e-7), "inconsistent " + k)
    grads = record["gradients"]
    shared = mode in ("SS", "SD")
    require(("shared_a" in grads) == shared and ("attn_f" in grads) == direct
            and ("attn_q" in grads) == (second and not shared)
            and ("z" in grads) == (mode != "V") and ("norm_z" in grads) == (mode != "V")
            and ("z_summary" in grads) == (mode not in ("V", "SS", "IS")), "gradient spaces")
    for space, scope, row in _spaces(record):
        _check_geometry(space, row, (b,) if scope == "window" else ())
        if space.startswith("attn_"):
            require(("cos" in row) == shared, "cross-parameter angle")
        if space in ("z", "z_summary"):
            require("gate_h" not in row, "touch in history gate")
    for name in ("attn_f", "attn_q"):
        if name in grads:
            g = grads[name]
            for key in ("full", "direct", "second"):
                if key in g["qkv"]:
                    require(math.isclose(g["qkv"][key], math.hypot(*(g[k][key] for k in "qkv")),
                                         rel_tol=1e-6, abs_tol=1e-15), "QKV norm mismatch")
    for k, v in grads["edge_l2"].items():
        _matrix(v, b, k)
    sizes = grads["readout"]
    require(isinstance(sizes["parameter_l2"], dict) and sizes["parameter_l2"]
            and all(x >= 0 for x in sizes["parameter_l2"].values()), "readout parameter gradients")
    require(0 <= sizes["nonzero_elements"] <= sizes["nonzero_tensor_numel"] <= sizes["connected_numel"],
            "gradient element counts")
    if "updates" in record:
        updates = record["updates"]
        for values in updates["parameter_l2"].values():
            start, change, relative = (values[k] for k in ("initial", "change", "relative"))
            require(start >= 0 and change >= 0 and
                    (math.isclose(relative, change / start) if start else relative is None),
                    "relative parameter update")
        change = math.hypot(*(v["change"] for v in updates["parameter_l2"].values()))
        require(math.isclose(updates["change_l2"], change, rel_tol=1e-6)
                and (step != 0 or change == 0), "parameter update magnitude")


def _load(path, mode, step):
    """Isolate malformed entries. Never take the first result for a duplicated tau."""
    if not path.is_file():
        return {}, {t: ("missing_file", "") for t in TAUS}, None, []
    raw = path.read_bytes()
    digest = _sha(raw)
    errors = (KeyError, ValueError, TypeError, IndexError, OverflowError, AttributeError)
    try:
        records = json.loads(raw)
        require(isinstance(records, list), "expected list")
    except errors as exc:
        return {}, {t: ("invalid", str(exc)) for t in TAUS}, digest, []
    groups, issues = defaultdict(list), []
    for i, r in enumerate(records):
        try:
            groups[_tau(r)].append(r)
        except errors as exc:
            issues.append(f"record {i}: {exc}")
    accepted, status = {}, {}
    for tau in TAUS:
        if not groups[tau]:
            status[tau] = ("missing_tau", "")
        elif len(groups[tau]) > 1:
            status[tau] = ("duplicate_tau", "excluded every copy")
        else:
            try:
                r = groups[tau][0]
                json.dumps(r, allow_nan=False)
                _validate(r, mode, step)
                accepted[tau] = r
                status[tau] = ("ok", "")
            except errors as exc:
                status[tau] = ("invalid", str(exc))
    return accepted, status, digest, issues


def gate_stats(a):
    if not a.size:
        return {"n": 0}
    x = a.astype("f")
    low, high = int((x <= .05).sum()), int((x >= .95).sum())
    p05, p50, p95 = np.quantile(a, [.05, .5, .95])
    return dict(n=a.size, mean=float(a.mean()), sd=float(a.std()), min=float(a.min()),
                p05=float(p05), p50=float(p50), p95=float(p95), max=float(a.max()),
                low=low, high=high, saturated_fraction=(low + high) / a.size)


def gate_effects(a, progress):
    """Balanced crossed grid [tau, window, action]. Orthogonal main effects."""
    result = gate_stats(a)
    if not a.size:
        return result
    result["near_constant"] = bool(np.ptp(a) <= .01)
    average = a.mean()
    deviations = [a.mean(axis=axes, keepdims=True) - average
                  for axes in ((1, 2), (0, 1), (0, 2))]
    deviations.append(a - average - sum(deviations))
    variances = [np.mean(x*x) for x in deviations]
    total = a.var()
    if np.ptp(a) == 0:
        variances, total = [0.] * 4, 0.
    require(np.isclose(sum(variances), total, rtol=1e-7, atol=1e-15), "gate variance closure")
    for name, var in zip(EFFECTS, variances):
        result[name + "_sd"] = math.sqrt(var)
        result[name + "_share"] = float(var / total) if total > 0 else None
    if set(progress) == {"1/4", "3/4"}:
        p = np.asarray(progress)
        result["progress_shift"] = float(a[:, p == "3/4"].mean() - a[:, p == "1/4"].mean())
    return result


def _gate_tables(write, key, records, index, complete):
    metrics = {}
    lengths = np.array(next(iter(records.values()))["length"])
    for gate in next(iter(records.values()))["gates"]:
        active = lengths >= 0 if gate == "gf" else lengths > 0
        a = np.stack([r["gates"][gate]["values"] for r in records.values()])[:, active, :]
        selected = [row for row, valid in zip(index, active) if valid]
        p = [row[-1] for row in selected]

        def marginal(axis, value, data, **where):
            write("gates", **key, gate=gate, axis=axis, value=value, **where, **gate_stats(data))

        for tau, block in zip(records, a):
            marginal("tau", tau, block)
        for i in range(16):
            marginal("position", i, a[:, :, i])
        for j, (ep, t, progress) in enumerate(selected):
            marginal("window", j, a[:, j], episode=ep, t=t, progress=progress)
        for label in sorted(set(p)):
            marginal("progress", label, a[:, np.array(p) == label], progress=label)
        if complete:
            effects = gate_effects(a, p)
            write("gate_effects", **key, gate=gate, **effects)
            metrics.update({f"{gate}_{k}": v for k, v in effects.items() if f"{gate}_{k}" in METRICS})
    return metrics


def _gradient_summary(rows):
    result = {"n": len(rows)}
    for k in GRAD:
        values = [r[k] for r in rows if r.get(k) is not None]
        if values:
            result[k] = float(np.median(values))
        if k in ("cos", "sum_cos_second"):
            name = "negative" if k == "cos" else "reversal"
            result[k + "_n"] = len(values)
            result[name] = sum(x < 0 for x in values)
            if values:
                result[name + "_fraction"] = result[name] / len(values)
    result["max_add_error_rel"] = max(r["add_error_rel"] for r in rows)
    return result


def _detail(write, key, records, aligned):
    groups = defaultdict(list)
    metrics = defaultdict(list)
    for tau, r in records.items():
        idx = _progress(r)
        progress = np.array([row[-1] for row in idx])
        data = dict(mse=np.asarray(r["mse_per_action"]),
                    **{k: np.asarray(v["values"]) for k, v in r["gates"].items()},
                    **{k: np.asarray(v) for k, v in r["norms"].items()})
        metrics["loss"].append(r["loss"])
        for k in r["norms"]:
            metrics[k].append(float(data[k].mean()))
        for i, (episode, t, label) in enumerate(idx):
            write("windows", **key, tau=tau, episode=episode, t=t, progress=label,
                  length=r["length"][i], **{k: v[i].mean() for k, v in data.items()})
        for edge in ("route_f", "route_q"):
            if edge in r["gradients"]["edge_l2"]:
                data[edge + "_l2"] = np.asarray(r["gradients"]["edge_l2"][edge])
        for label in sorted(set(progress)):
            mask = progress == label
            means = {k: v[mask].mean(0) for k, v in data.items()}
            for i in range(16):
                write("positions", **key, tau=tau, progress=label, position=i,
                      windows=int(mask.sum()), **{k: v[i] for k, v in means.items()})

        err = 0.
        for space, scope, row in _spaces(r):
            for i in range(len(idx) if scope == "window" else 1):
                window = scope == "window"
                values = {k: v[i] if window else v for k, v in row.items() if k in GRAD}
                where = dict(zip(INDEX, idx[i])) if window else {}
                write("gradients", **key, tau=tau, second_route=r["second_route"],
                      space=space, scope=scope, **where, **values)
                groups[space, scope, "all"].append(values)
                if window:
                    groups[space, scope, idx[i][-1]].append(values)
                err = max(err, values["add_error_rel"])
        info = r["gradients"]["readout"]
        write("readout", **key, tau=tau, loss=r["loss"], max_add_error_rel=err,
              **{k: info[k] for k in ("connected_numel", "nonzero_tensor_numel", "nonzero_elements")})
        for name, norm in info["parameter_l2"].items():
            write("readout_weights", **key, tau=tau, parameter=name, gradient_l2=norm)

    if not aligned:
        return {}
    result = {k: float(np.mean(v)) for k, v in metrics.items()}
    for (space, scope, label), rows in groups.items():
        summary = _gradient_summary(rows)
        write("gradient_summary", **key, second_route=r["second_route"], space=space,
              scope=scope, progress=label, **summary)
        if (space, scope, label) == ("z", "window", "all"):
            result.update({"z_" + k: v for k, v in summary.items() if "z_" + k in METRICS})
    return result


def _model(write, task, mode, seed, step, records, issues):
    key = dict(task=task, mode=mode, seed=seed, step=step)
    if not records:
        write("models", **key, status="absent", taus=0)
        return "absent", {}, {}
    r = next(iter(records.values()))
    idx = _progress(r)
    eps = {row[0] for row in idx if row[0] is not None}
    sig = _signature(r)
    aligned = not _different([_signature(x) for x in records.values()])
    status = "ok"
    if not aligned:
        status = "input_mismatch"
    elif len(records) < len(TAUS):
        status = "partial"
    elif len(eps) != 4 or len(idx) != 8 or any(x[-1] == "unknown" for x in idx) or min(r["length"]) < 1:
        status = "off_protocol_windows"
    elif any(x["step"] is None for x in records.values()):
        status = "step_unconfirmed"
    if aligned and mode in ("SS", "IS", "POS") and any(
        x["gates"][gate]["values"] != r["gates"][gate]["values"]
        for x in records.values() for gate in r["gates"]
    ):
        status = "unexpected_tau_dependent_gate"
    metrics = _detail(write, key, records, aligned)
    updates = [x["updates"] for x in records.values() if "updates" in x]
    if not updates:
        issues.append(dict(**key, reason="no initial-weight update record"))
    elif any(u != updates[0] for u in updates[1:]):
        issues.append(dict(**key, reason="different parameter updates across tau"))
        status = "update_mismatch"
    else:
        metrics["change_l2"] = updates[0]["change_l2"]
        for name, item in updates[0]["parameter_l2"].items():
            write("updates", **key, parameter=name, initial_l2=item["initial"],
                  change_l2=item["change"], relative=item["relative"])
    if aligned:
        metrics.update(_gate_tables(write, key, records, idx, status == "ok"))
    write("models", **key, status=status, taus=len(records), windows=len(idx), episodes=len(eps),
          second_route=r["second_route"], **metrics)
    return status, sig, metrics


def _fixed_groups(write, models, issues):
    """Exclude drifting cohorts symmetrically, without selecting a preferred seed."""
    grouped = defaultdict(list)
    for (task, mode, seed, step), (status, sig, _) in models.items():
        if status == "ok":
            grouped[task, mode].append(sig)
    conflicts = set()
    for (task, mode), signatures in grouped.items():
        mismatch = _different(signatures)
        if mismatch:
            issues.append(dict(task=task, mode=mode, reason="across seeds or steps: " + ",".join(mismatch)))
            conflicts.add((task, mode))
    eligible, values = {}, defaultdict(list)
    for key, (status, sig, metrics) in models.items():
        task, mode, seed, step = key
        if status == "ok" and (task, mode) in conflicts:
            status = "fixed_input_drift"
        write("eligibility", **dict(zip(KEY, key)), status=status)
        eligible[key] = status, sig, metrics
        if status == "ok":
            for metric, value in metrics.items():
                values[task, mode, step, metric].append((seed, value))
    for (task, mode, step, metric), pairs in values.items():
        v = [x for _, x in pairs]
        write("mode_summary", task=task, mode=mode, step=step, metric=metric, n=len(v),
              seeds="|".join(str(seed) for seed, _ in pairs), mean=math.fsum(v)/len(v),
              min=min(v), max=max(v))
    return eligible


def _gate_trajectory(write, folder, models):
    # Step zero is constant by construction and must not count as persistence.
    groups = defaultdict(list)
    for row in _rows(folder, "gate_effects"):
        task, mode, seed, step = row["task"], row["mode"], int(row["seed"]), int(row["step"])
        if step > 0 and models[task, mode, seed, step][0] == "ok":
            groups[task, mode, seed, row["gate"]].append(row)
    for (task, mode, seed, gate), rows in groups.items():
        ranges = [float(x["max"]) - float(x["min"]) for x in rows]
        count = sum(x["near_constant"] == "True" for x in rows)
        write("gate_trajectory", task=task, mode=mode, seed=seed, gate=gate, n=len(rows),
              trained_steps="|".join(x["step"] for x in rows), near_constant_steps=count,
              near_constant_all_four=count == 4 if len(rows) == 4 else None,
              min_range=min(ranges), max_range=max(ranges),
              mean_saturated_fraction=math.fsum(float(x["saturated_fraction"]) for x in rows)/len(rows))


def _contrasts(write, models, issues):
    paired, endpoint = Counter(), []
    groups = defaultdict(list)
    by_task_seed = defaultdict(dict)
    for (task, mode, seed, step), result in models.items():
        by_task_seed[task, seed, step][mode] = result
    for (task, seed, step), entries in by_task_seed.items():
        for contrast, weights in CONTRASTS.items():
            if not weights.keys() <= entries.keys():
                continue
            bad = [f"{m}={entries[m][0]}" for m in weights if entries[m][0] != "ok"]
            values = {}
            if bad:
                status, reason = "incomplete", ",".join(bad)
            else:
                mismatch = _different([entries[m][1] for m in weights])
                if mismatch:
                    status, reason = "unpaired", ",".join(mismatch)
                    issues.append(dict(task=task, seed=seed, step=step, contrast=contrast,
                                       reason="paired inputs differ: " + reason))
                else:
                    status, reason = "ok", ""
                    for k in METRICS:
                        if all(k in entries[m][2] for m in weights):
                            values[k] = math.fsum(w * entries[m][2][k] for m, w in weights.items())
                            groups[task, step, contrast, k].append((seed, values[k]))
            paired[status] += 1
            write("contrasts", task=task, seed=seed, step=step, contrast=contrast,
                  status=status, reason=reason, **values)
    for (task, step, contrast, k), pairs in groups.items():
        values = [v for _, v in pairs]
        row = dict(task=task, step=step, contrast=contrast, metric=k,
                   n=len(values), seeds="|".join(str(seed) for seed, _ in pairs),
                   mean=math.fsum(values)/len(values), min=min(values), max=max(values),
                   positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values),
                   zero=sum(v == 0 for v in values))
        write("contrast_summary", **row)
        if step == 8000 and k in ("loss", "change_l2", "direct", "history_visual", "query_correction",
                                  "z_direct_over_second", "z_cos", "z_reversal_fraction",
                                  "gf_saturated_fraction", "gq_saturated_fraction", "gh_saturated_fraction"):
            endpoint.append(row)
    return dict(paired), endpoint


def _rows(folder, table):
    with (folder / f"{table}.csv").open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def _check_tables(folder):
    """Recompute reported contrasts from seed-level model rows, and gates from windows."""
    models = {(r["task"], r["mode"], r["seed"], r["step"]): r for r in _rows(folder, "models")}
    deltas = defaultdict(list)
    for row in _rows(folder, "contrasts"):
        if row["status"] != "ok":
            continue
        task, seed, step, contrast = (row[k] for k in ("task", "seed", "step", "contrast"))
        for k in METRICS:
            if not row[k]:
                continue
            value = math.fsum(w*float(models[task, mode, seed, step][k])
                              for mode, w in CONTRASTS[contrast].items())
            require(math.isclose(value, float(row[k]), abs_tol=1e-12), "seed contrast mismatch")
            deltas[task, step, contrast, k].append(value)
    n = len(deltas)
    for row in _rows(folder, "contrast_summary"):
        values = deltas.pop(tuple(row[k] for k in ("task", "step", "contrast", "metric")))
        require(len(values) == int(row["n"]) and sum(v > 0 for v in values) == int(row["positive"])
                and sum(v < 0 for v in values) == int(row["negative"])
                and math.isclose(math.fsum(values)/len(values), float(row["mean"]), abs_tol=1e-12),
                "seed summary mismatch")
    require(not deltas, "omitted seed summaries")
    windows = defaultdict(list)
    for row in _rows(folder, "gates"):
        if row["axis"] == "window":
            windows[tuple(row[k] for k in (*KEY, "gate"))].append(row)
    count = 0
    for row in _rows(folder, "gate_effects"):
        items = windows[tuple(row[k] for k in (*KEY, "gate"))]
        size = sum(int(x["n"]) for x in items)
        sat = sum(int(x["low"]) + int(x["high"]) for x in items)
        require(size == int(row["n"]) and math.isclose(sat / size, float(row["saturated_fraction"]))
                and math.isclose(math.fsum(float(x["mean"])*int(x["n"]) for x in items)/size,
                                 float(row["mean"]), abs_tol=1e-12), "gate denominator or mean mismatch")
        count += 1
    errors = [float(r["max_add_error_rel"]) for r in _rows(folder, "readout")]
    return dict(verified_contrast_means=n, verified_gate_summaries=count,
                max_add_error_rel=max(errors, default=None))


def _save(folder, name, value):
    with (folder / name).open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def _file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def report(run, out):
    run, out = Path(run), Path(out)
    require(run.is_dir(), "run directory does not exist")
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "output must be new or empty")
    require(not out.resolve().is_relative_to((run / "train").resolve()), "output inside training data")
    jobs, plan_sha = plan(run)
    out.mkdir(parents=True, exist_ok=True)
    models, issues, counts, references = {}, [], Counter(), {}
    with ExitStack() as stack:
        writers = {}
        for name, fields in TABLES.items():
            stream = stack.enter_context((out / f"{name}.csv").open("x", newline="", encoding="utf8"))
            writers[name] = csv.DictWriter(stream, fields)
            writers[name].writeheader()
            if name == "gate_effects":
                gate_stream = stream

        def write(table, **row):
            writers[table].writerow(row)

        for task, mode, seed in jobs:
            for step in STEPS:
                key = dict(task=task, mode=mode, seed=seed, step=step)
                path = Path("train") / task / f"{mode}_s{seed}" / "probes" / f"step{step}.json"
                records, status, digest, extra = _load(run / path, mode, step)
                issues.extend(dict(**key, reason=e) for e in extra)
                for tau, (state, reason) in status.items():
                    counts[state] += 1
                    write("coverage", **key, tau=tau, file=path.as_posix(), sha256=digest,
                          status=state, reason=reason)
                result = _model(write, task, mode, seed, step, records, issues)
                models[task, mode, seed, step] = result
                if result[0] == "ok":
                    ref = references.setdefault(task, {})
                    mismatch = _different([ref, result[1]])
                    for k, v in result[1].items():
                        ref.setdefault(k, v)
                    if mismatch:
                        issues.append(dict(**key, reason="task-wide fixed inputs differ: " + ",".join(mismatch)))
                elif result[0] != "absent":
                    issues.append(dict(**key, reason=result[0]))
        models = _fixed_groups(write, models, issues)
        gate_stream.flush()
        _gate_trajectory(write, out, models)
        pair_counts, endpoints = _contrasts(write, models, issues)

    checks = _check_tables(out)
    step_counts = Counter(v[0] for v in models.values())
    tasks = {}
    for task in dict.fromkeys(j[0] for j in jobs):
        rows = [v for k, v in models.items() if k[0] == task]
        tasks[task] = dict(planned_steps=len(rows), step_status=dict(Counter(v[0] for v in rows)))
    gates = [r for r in _rows(out, "gate_effects") if r["step"] == "8000"
             and models[r["task"], r["mode"], int(r["seed"]), 8000][0] == "ok"]
    gr = [r for r in _rows(out, "gradient_summary")
          if r["step"] == "8000" and r["progress"] == "all" and
          ((r["space"] in ("z", "shared_a") and r["scope"] == "window")
           or (r["space"] == "attn_f.qkv" and r["mode"] in ("SS", "SD")))
          and models[r["task"], r["mode"], int(r["seed"]), 8000][0] == "ok"]

    def numeric(rows):
        labels = {"task", "mode", "space", "scope", "progress", "second_route", "metric", "seeds"}

        def convert(k, v):
            if not v:
                return None
            if k == "near_constant":
                return v == "True"
            return v if k in labels or (k == "gate" and v in GATES) else json.loads(v)

        return [{k: convert(k, v) for k, v in row.items()} for row in rows]

    mode_means = [r for r in _rows(out, "mode_summary") if r["step"] == "8000"
                  and r["metric"] in ("loss", "change_l2", "z_direct_over_second",
                                      "z_cos", "z_reversal_fraction", "direct", "history_visual")]
    _save(out, "endpoint.json", dict(step=8000, paired_contrasts=endpoints, modes=numeric(mode_means),
                                      gates_by_seed=numeric(gates), gradients_by_seed=numeric(gr)))
    _save(out, "checks.json", dict(**checks, issues=issues))
    summary = dict(
        schema="adaptive_probe_report_v1", train_plan_sha256=plan_sha,
        planned_models=len(jobs), planned_steps=len(models), planned_tau_records=len(models)*len(TAUS),
        tau_records=dict(counts), model_steps=dict(step_counts), contrasts=pair_counts,
        tasks=tasks, issues=len(issues), checks=checks,
        complete=step_counts["ok"] == len(models) and not issues,
        interpretation=[
            "Fixed training probes only. No rollout stages, task success, causal attribution or model selection.",
            "Within each demonstration the earlier and later preselected windows denote relative progress "
            "1/4 and 3/4. Their membership follows the frozen sampling contract. They are not physical phases.",
            "Only complete aligned grids with four pairs and positive history enter effects and contrasts. "
            "Coverage lists missing and invalid records. Each contrast requires equal common input hashes. "
            "Task-wide discrepancies are separately flagged in checks.json.",
            "Gate marginals use active rows. Low <= 0.05, high >= 0.95. Near constant is a descriptive "
            "range <= 0.01. Main-effect variances use the balanced tau x window x action grid. Interaction "
            "contains all remaining variation. Window dependence includes target and paired noise variation.",
            "Model metrics are grid means of normalized FM loss and token norms. Gradient summaries are "
            "medians of defined entries. z metrics use individual windows. Reversal divides negative "
            "sum_cos_second by defined values only. A negative dot product alone is insufficient.",
            "Parameter directions refer to a batch-mean loss. Attn_f/attn_q of independent modes have "
            "no cross-parameter angles. Fixed gradients omit gate inputs. Full gradients include gate "
            "inputs and any base path. The second route is a direct residual for DPX and a query otherwise.",
            "Eligibility excludes an entire task-mode cohort if fixed inputs vary across its seeds or "
            "steps. Gate trajectories exclude step zero. No persistence claim is made for a partial grid.",
            "Updates are L2 differences from initialization counted once per step. Blank means unavailable "
            "or undefined. Paired differences use the named order, equal seed weight and the last step "
            "only for endpoint.json. Small denominators describe the probed cases only.",
        ],
    )
    _save(out, "summary.json", summary)
    _save(out, "sha256.json", {p.name: _file_sha(p) for p in sorted(out.iterdir())})
    return summary


def verify(run, out):
    """Regenerate all evidence against the current inputs without modifying the report."""
    out = Path(out)
    with TemporaryDirectory(prefix="adaptive-probe-verify-") as tmp:
        summary = report(run, tmp)
        for source in sorted(Path(tmp).iterdir()):
            existing = out / source.name
            require(existing.is_file() and _file_sha(existing) == _file_sha(source),
                    f"changed report or source inputs: {source.name}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="compare all outputs with a fresh computation")
    args = parser.parse_args(argv)
    result = (verify if args.verify else report)(args.run, args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("tasks", "interpretation")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
