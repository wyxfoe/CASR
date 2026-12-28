"""Recompute fixed-probe diagnostics from the light JSON records. No training dependencies."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from .core import PROBES, array_sha, check, digest, is_hash, matches
from .gradients import close, gradient_rows
from .rollouts import gate_names, gate_stats, noise_sample, variation


def gate_effects(values):
    """Balanced [tau, trajectory window, action] main effects. Interactions remain residual."""
    x = np.asarray(values, dtype=float)
    check(x.shape == (3, 8, 16) and np.all((0 <= x) & (x <= 1)), "gate grid")
    spread = float(np.ptp(x))
    result = dict(**gate_stats(x), span=spread, near_constant=spread <= .01)
    result["saturated_fraction"] = (result["le_005"]+result["ge_095"])/x.size
    result.update(variation(x, ("tau", "window", "action")))
    return result


def matrix(data, name):
    a = np.asarray(data, float)
    check(a.shape == (8, 16) and np.all(a >= 0) and np.isfinite(a).all(), "bad probe "+name)
    return a


def forward(z, key):
    mode = key["mode"]
    check(set(z["gates"]) == set(gate_names(mode)), "wrong probe gates")
    gates = {}
    for gate, row in z["gates"].items():
        x = gates[gate] = matrix(row["values"], gate)
        check((x <= 1).all() and (key["step"] or (x == .5).all()), "gate range or initialization")
        stats = gate_stats(x)
        stats["p25"], stats["p75"] = np.percentile(x, [25, 75])
        for scope in ("all", "active"):
            for k, value in stats.items():
                if k in ("n", "ge_095", "le_005"):
                    check(row[scope][k] == value, "probe gate counts")
                else:
                    check(abs(row[scope][k]-value) <= 2e-6, "probe gate quantile "+k)

    norms = {k: matrix(v, k) for k, v in z["norms"].items()}
    required = {"h", "x", "c", "q", "y", "r_valid", "history_visual", "delta"}
    products = dict(history_visual=gates["gh"]*norms["r_valid"])
    if "gf" in gates:
        required.update(("a", "f", "direct"))
        products["direct"] = gates["gf"]*norms["f"]
    if "gq" in gates:
        term = "extra_direct" if mode == "DPX" else "query_correction"
        required.update(("u", term))
        products[term] = gates["gq"]*norms["u"]*(gates["gh"] if mode == "DPX" else 1)
    check(norms.keys() == required, "forward term coverage")
    for k, v in products.items():
        check(np.allclose(norms[k], v, rtol=2e-5, atol=1e-9), "wrong weighted term "+k)
    if mode in ("SS", "SD"):
        check(np.array_equal(norms["a"], norms["u"]), "unshared SS/SD outputs")
    check(key["step"] or not norms["delta"].any(), "nonzero step zero delta")
    return gates, {name+"_mean_l2": a.mean() for name, a in norms.items()}


def updates(z, model, step):
    data = z["updates"]
    table = data["parameter_l2"]
    check(table.keys() == model["_init"].keys(), "probe parameter names")
    for row in table.values():
        start, change = row["initial"], row["change"]
        check(min(start, change) >= 0, "negative update norm")
        if start:
            close(row["relative"], change/start, "relative update")
        else:
            check(row["relative"] is None, "relative update for zero initialization")
    close(data["change_l2"], math.hypot(*(r["change"] for r in table.values())), "total update")
    check(bool(step) == bool(data["change_l2"]), "initial vs updated weights")
    return dict(change_l2=data["change_l2"], changed_tensors=sum(r["change"] > 0 for r in table.values()),
                readout_change_l2=math.hypot(*(r["change"] for k, r in table.items() if k.startswith("casr."))))


def verify_probe(data, model, step):
    mode, task = model["mode"], model["task"]
    ids = model["_probe_ids"]
    labels = dict(task=task, mode=mode, seed=model["seed"], step=step)
    check(len(data) == 3 and len(ids) == 8 and len({e for e, t in ids}) == 4 and
          all(u[0] == v[0] and 0 < u[1] < v[1] for u, v in zip(ids[::2], ids[1::2])), "probe windows")
    lengths = np.array([min(31, t) for e, t in ids], np.int64)
    noise = np.stack([noise_sample(task, e, t) for e, t in ids])
    common = dict(noise=array_sha(noise), length=array_sha(lengths))
    inputs = {"current", "cond", "x1", "length", "noise", "tau"}
    if mode != "NH":
        inputs.add("past")
    if mode != "V":
        inputs.add("touch")
    if mode not in ("V", "NF"):
        inputs.add("instant")
    route = None if mode in ("V", "D") else "extra_direct" if mode == "DPX" else "query"
    gates, terms, gradients = defaultdict(list), [], []
    for tau, z in zip((.1, .5, .9), data):
        times = np.full(8, tau, dtype=np.float32)
        matches(z, dict(schema="adaptive_probe_v1", mode=mode, step=step, precision="fp32_matmul_high",
                        batch=8, ids=ids, length=lengths.tolist(), tau=times.tolist(), action_index=list(range(16)),
                        second_route=route), "fixed probe")
        check(z["sha256"].keys() == inputs and all(is_hash(h) for h in z["sha256"].values()),
              "probe inputs")
        matches(z["sha256"], dict(**common, tau=array_sha(times)), "fixed probe hash")
        common.update((k, h) for k, h in z["sha256"].items() if k != "tau")
        close(z["loss"], matrix(z["mse_per_action"], "MSE").mean(), "velocity MSE")
        key = dict(**labels, tau=tau, second_route=route)
        maps, norms = forward(z, key)
        if mode == "POS":
            check(all(np.allclose(g, gates[k][0], rtol=1e-5, atol=1e-6)
                      for k, g in maps.items() if k in gates), "POS gates vary with fixed-window tau")
        for name, values in maps.items():
            gates[name].append(values)
        check(z["updates"] == data[0]["updates"], "parameter changes differ across probe tau")
        g = list(gradient_rows(z, key))
        gradients.extend(g)
        read = z["gradients"]["readout"]
        check(read["connected_numel"] == model["casr_params"] and
              {"casr."+k for k in read["parameter_l2"]} ==
              {k for k in model["_init"] if k.startswith("casr.")}, "readout parameter coverage")
        terms.append(dict(**key, loss=z["loss"], **norms, **updates(z, model, step),
                          max_add_error_rel=max(r["add_error_rel"] for r in g),
                          **{k: v for k, v in read.items() if k != "parameter_l2"}))
    effects = []
    for name, values in gates.items():
        row = gate_effects(values)
        if mode in ("SS", "IS"):
            check(row["span"] == 0, "static gate varies across probes")
        effects.append(dict(**labels, gate=name, **row))
    params = data[0]["updates"]["parameter_l2"]
    common["initial_l2"] = digest({k: r["initial"] for k, r in params.items()})
    return common, dict(probe_terms=terms, probe_gates=effects, probe_gradients=gradients)


def trajectories(effects):
    groups = defaultdict(list)
    for r in effects:
        if r["step"] != 0:
            groups[r["task"], r["mode"], r["seed"], r["gate"]].append(r)
    result = []
    for (task, mode, seed, gate), rows in groups.items():
        steps = sorted(r["step"] for r in rows)
        count = sum(r["near_constant"] for r in rows)
        result.append(dict(task=task, mode=mode, seed=seed, gate=gate, static=mode in ("SS", "IS"),
                           trained_steps=steps, near_constant_steps=count,
                           near_constant_all_four=count == 4 if steps == PROBES[1:] else None,
                           mean_span=np.ptp([r["mean"] for r in rows]),
                           min_span=min(r["span"] for r in rows), max_span=max(r["span"] for r in rows),
                           saturated_fraction=np.mean([r["saturated_fraction"] for r in rows])))
    return result


def collect_probes(plan, models, sources, errors):
    tables = {k: [] for k in ("probe_coverage", "probe_terms", "probe_gates", "probe_gradients")}
    pending, groups = [], defaultdict(lambda: defaultdict(list))
    for key in plan.train:
        task, mode, seed = key
        for step in PROBES:
            row = dict(task=task, mode=mode, seed=seed, step=step, status="missing", issue="training pending")
            tables["probe_coverage"].append(row)
            if key not in models:
                continue
            source = sources[key]
            name = f"probes/step{step}.json"
            row.update(sha256=source.declared[name], issue="awaiting "+name)
            if not (source.folder/name).is_file():
                continue
            try:
                hashes, data = verify_probe(source.json(name), models[key], step)
            except errors as err:
                row.update(status="invalid", issue=type(err).__name__+" "+str(err)[:220])
                continue
            row.update(status="valid", issue="", inputs=hashes)
            pending.append((row, data))
            for field, h in hashes.items():
                scope = key if field == "initial_l2" else task
                groups[scope, field][h].append(row)
    for (_, field), by_value in groups.items():
        if len(by_value) > 1:
            for rows in by_value.values():
                for row in rows:
                    row.update(status="invalid", issue="probe mismatch "+field)
    for row, data in pending:
        if row["status"] == "valid":
            for name, values in data.items():
                tables[name].extend(values)
    tables["probe_trajectory"] = trajectories(tables["probe_gates"])
    return tables
