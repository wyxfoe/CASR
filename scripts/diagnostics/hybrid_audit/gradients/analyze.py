"""Validate and summarize saved probe columns with NumPy, without a model.

Read C_gradients/primary/<task>/<mode>_s<seed>.npz and join each file by
rows to shared/<task>/windows.csv. The optional B directory contains the same
tasks and filenames. Only FM losses and their actual row IDs are compared.
A raw probe dictionary with shape [N] / [N,16] can also be checked with
validate(columns).

    python analyze.py C_gradients/primary --out C_gradients/review --by-phase

fm.csv lists per-group FM losses, gate derivatives, input gradient norms and
maximum additivity errors. pairs.csv compares query (left) with direct (right)
and separately 7/8 joint (left) with 1/8 grip (right). right_on_left is the
inner product divided by the squared left norm. left_opposed is the fraction
where the combined gradient points against the left gradient. mixed.csv splits
the total query-direct dot into its four signed loss terms. steps.csv compares
single-step FM gradients with whole-window gradients indexed by T slot.

Missing comparisons stay blank with n_pair=0. Counts describe the stratified
sample. Means, rates and quantiles weight its windows equally within each group.
No pooling of tau, train/validation, files or seeds. Repeated windows along a
trajectory are correlated. No significance or causal claims follow from these
endpoint gradients.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


LOSSES = ("joint", "grip", "total")
PROJECTIONS = ("q_act", "k_tac", "v_tac")
SPACES = ("t", "p", *PROJECTIONS)
TAU = np.array([0., .25, .5, .75, 1.])
CHECKS = ("check_t_route", "check_projection_route", "check_loss_mix", "check_h_mean")
FM = ("fm_joint_mse", "fm_grip_mse", "fm_mse")
SCALARS = (*FM, "tac_gate", "query_active", "direct_active", *CHECKS,
           *(f"gate_{loss}" for loss in LOSSES),
           *(f"{k}_{l}_l2" for k in ("x", "zn") for l in LOSSES))
BRANCHES = ("query", "direct", "sum")
METRICS = ("query_l2", "direct_l2", "sum_l2", "dot", "ratio", "cos", "neg",
           "cancel", "direct_on_query", "query_on_direct")
JG = (*BRANCHES, "query_direct", "direct_query")


def _columns():
    for name in SCALARS:
        yield name, ()
    for name in FM:
        yield name + "_h", (16,)
    for space in SPACES:
        for suffix in (("", "_h", "_slot") if space == "t" else ("",)):
            tail = (16,) if suffix else ()
            for loss in LOSSES:
                for name in METRICS:
                    yield f"{space}_{loss}_{name}{suffix}", tail
            for pair in JG:
                yield f"{space}_jg_{pair}_cos{suffix}", tail


def _require(condition, name):
    if not np.all(condition):
        raise ValueError("Gradient audit failed for " + name)


def _close(a, b, name, scale=None, tol=3e-6):
    if scale is None:
        scale = np.maximum(np.abs(a), np.abs(b))
    _require(np.abs(a - b) <= tol * np.maximum(scale, 1e-30), name)


def _defined(value, valid, name):
    _require(np.where(valid, np.isfinite(value), np.isnan(value)), name + " missingness")


def _check_space(c, space, suffix):
    def col(name):
        return c[space + "_" + name + suffix]

    for loss in LOSSES:
        tag = f"{space}_{loss}{suffix}"
        q, d, s, dot, ratio, cos, neg, cancel, dq, qd = (
            col(f"{loss}_{k}") for k in METRICS)
        for branch, v in zip(BRANCHES, (q, d, s)):
            _require(np.isfinite(v) & (v >= 0), tag + " " + branch)
            if branch != "sum":
                _require(v[c[branch + "_active"] == 0] == 0, tag + " disabled " + branch)
        _require(np.isfinite(dot), tag + " dot")
        valid = (q > 0) & (d > 0)
        for key, a in zip(METRICS[4:], (ratio, cos, neg, cancel, dq, qd)):
            _defined(a, valid, tag + " " + key)
        _close(dot, np.nan_to_num(cos) * q * d, tag + " dot", q*d)
        _close(s*s, q*q + d*d + 2*dot, tag + " sum", (q+d)**2, 1e-3)
        _require(np.abs(cos[valid]) <= 1, tag + " cosine")
        _require(neg[valid] == (cos[valid] < 0), tag + " sign")
        q, d, s = q[valid], d[valid], s[valid]
        _close(ratio[valid], q/d, tag + " ratio")
        _close(cancel[valid], np.clip(1-s/(q+d), 0, 1), tag + " cancellation", 1)
        _close(dq[valid]*q*q, dot[valid], tag + " direct_on_query", q*d)
        _close(qd[valid]*d*d, dot[valid], tag + " query_on_direct", q*d)
    # Native total gradient = 7/8 J + 1/8 G. Reconstruct norms and dot
    # independently from signed within-path and cross-path cosines.
    cross = {}
    for pair in JG:
        left, right = pair.split("_") if "_" in pair else (pair, pair)
        j = col(f"joint_{left}_l2") * (7/8)
        g = col(f"grip_{right}_l2") / 8
        cos = col(f"jg_{pair}_cos")
        _defined(cos, (j*g) > 0, f"{space} jg {pair}{suffix}")
        _require(np.abs(np.nan_to_num(cos)) <= 1, "joint-grip cosine")
        cross[pair] = np.nan_to_num(cos) * j * g
        if left == right:
            _close(col(f"total_{pair}_l2")**2, j*j + g*g + 2*cross[pair],
                   f"{space} loss mix {pair}{suffix}", (j+g)**2, 2e-3)
    scale = (col("joint_query_l2") + col("joint_direct_l2")) * (
        col("grip_query_l2") + col("grip_direct_l2")) * (7/64)
    _close(cross["sum"], sum(cross[k] for k in JG if k != "sum"),
           f"{space} joint-grip dot{suffix}", scale, 2e-3)
    j, g = col("joint_dot") * (49/64), col("grip_dot") / 64
    _close(col("total_dot"), j + g + cross["query_direct"] + cross["direct_query"],
           f"{space} mixed dot{suffix}", (col("total_query_l2") * col("total_direct_l2")
                                        + abs(j) + abs(g) + scale), 2e-3)


def validate(columns):
    """Validate the entire result contract and return flattened float64 arrays."""
    shape = np.shape(columns["fm_mse"])
    _require(1 <= len(shape) <= 2 and all(shape), "row layout")
    c = {}
    for name, tail in _columns():
        a = np.asarray(columns[name], dtype=np.float64)
        _require(a.shape == shape + tail, name + " dimensions")
        c[name] = a.reshape((-1, *tail))
    for name in SCALARS:
        _require(np.isfinite(c[name]), name)
    for name in CHECKS:
        _require((c[name] >= 0) & (c[name] <= (2e-6 if name == "check_t_route" else 5e-4)), name)
    for name in FM:
        a = c[name + "_h"]
        _require(np.isfinite(a) & (a >= 0), name + " horizon")
        _close(c[name], a.mean(1), name + " horizon mean")
    for suffix in ("", "_h"):
        j, g, total = (c[k + suffix] for k in FM)
        _close(total, (7*j + g)/8, "FM weights" + suffix)
    for key in ("query_active", "direct_active"):
        _require(np.isin(c[key], (0, 1)), key)
    for name in LOSSES:
        _require(c["gate_" + name][c["direct_active"] == 0] == 0, "inactive gate")
        off = (c["query_active"] + c["direct_active"]) == 0
        _require(c[f"zn_{name}_l2"][off] == 0, "vision tactile gradient")
    for space in SPACES:
        _check_space(c, space, "")
    for suffix in ("_h", "_slot"):
        _check_space(c, "t", suffix)
    for loss in LOSSES:
        for space, components in (("t", None), ("p", PROJECTIONS)):
            for key in METRICS[:4]:
                name = f"{space}_{loss}_{key}"
                a = (c[name + "_slot"] if components is None else
                     np.stack([c[f"{p}_{loss}_{key}"] for p in components], 1))
                if key == "dot":
                    _close(c[name], a.sum(1), name + " components", abs(a).sum(1))
                else:
                    _close(c[name]**2, (a*a).sum(1), name + " components")
    return c


PROBE_SHA = "de3f9aefaef777ba1618f1281d8fbc74888ac3bce5e4a86c15ca28ea671f5326"
ROUTES = {"vision": (0, 0), "query": (1, 0), "parallel": (0, 1), "hybrid": (1, 1)}


def _index(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    index = {int(r["row"]): r for r in rows}
    _require(len(index) == len(rows) > 0, "duplicate or missing row IDs")
    _require(all(r["split"] in ("val", "train") and r["gradient"] in ("0", "1")
                 and r["episode"] and r["phase"] for r in rows), "window metadata")
    return index


def _axes(data, allowed):
    ids = data["rows"]
    _require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) == len(allowed)
             and set(ids.tolist()) == allowed, "missing, duplicate or unexpected rows")
    _require(np.array_equal(data["tau"], TAU), "flow time grid")
    _require(data["fm_mse"].shape == (len(TAU), len(ids)), "FM grid shape")
    return ids


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_grid(path, index, mode, features=None):
    eligible = {k for k, r in index.items() if r["gradient"] == "1"}
    with np.load(path, allow_pickle=False) as data:
        rows = _axes(data, eligible)
        c = validate(data)
    for k, expected in zip(("query_active", "direct_active"), ROUTES[mode]):
        _require(c[k] == expected, "filename / " + k)
    _require(np.ptp(c["tac_gate"]) == 0, "gate not constant across grid")
    task = path.parent.name
    receipt = path.with_suffix(".json")
    audit = dict(task=task, model=path.stem, n=len(rows), sha256=_digest(path),
                 receipt_checked=receipt.exists(), max_fm_gap=None, mean_fm_gap=None)
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        expected = dict(task=task, key=path.stem, role="gradients", smoke=False,
                        n=len(rows), tau=TAU.tolist(), precision="highest", probe=PROBE_SHA,
                        sha256=audit["sha256"])
        _require(all(saved.get(k) == v for k, v in expected.items()), "run receipt " + str(path))
    for k in CHECKS:
        audit[k] = float(c[k].max())
    if features:
        with np.load(features / task / path.name, allow_pickle=False) as data:
            other = _axes(data, set(index))
            lookup = {v: i for i, v in enumerate(other.tolist())}
            ref = data["fm_mse"][:, [lookup[i] for i in rows]].ravel()
        _require(np.isfinite(ref) & (ref >= 0), "feature FM losses")
        gap = abs(c["fm_mse"] - ref)
        audit.update(max_fm_gap=float(gap.max()), mean_fm_gap=float(gap.mean()))
    meta = {k: np.array([index[i][k] for i in rows]) for k in ("split", "episode", "phase")}
    return c, meta, audit


def _avg(a):
    v = a[np.isfinite(a)]
    return float(v.mean()) if v.size else None


def _pair(left, right, combined, cos):
    valid = np.isfinite(cos)
    a, b, s, z = (v[valid] for v in (left, right, combined, cos))
    ratio = a / b
    rl, lr = z / ratio, z * ratio
    return dict(n_pair=len(z), mean_left_l2=float(left.mean()), mean_right_l2=float(right.mean()),
                mean_sum_l2=float(combined.mean()), mean_dot=_avg(a*b*z), mean_cos=_avg(z),
                median_ratio=float(np.median(ratio)) if len(z) else None,
                median_cos=float(np.median(z)) if len(z) else None,
                negative_fraction=_avg(z < 0), mean_cancel=_avg(np.clip(1-s/(a+b), 0, 1)),
                median_right_on_left=float(np.median(rl)) if len(z) else None,
                median_left_on_right=float(np.median(lr)) if len(z) else None,
                left_opposed=_avg(rl < -1), right_opposed=_avg(lr < -1))


def _summarize(tables, c, mask, group, steps):
    def get(k):
        return c[k][mask]

    tables["fm"].append({**group, **{k: float(get(k).mean()) for k in SCALARS if k not in CHECKS},
                         **{k: float(get(k).max()) for k in CHECKS}})
    for space in SPACES:
        info = dict(**group, space=space)
        for loss in LOSSES:
            prefix = f"{space}_{loss}_"
            pair = _pair(*(get(prefix + k) for k in ("query_l2", "direct_l2", "sum_l2", "cos")))
            tables["pairs"].append(dict(**info, comparison="query_direct", loss_or_path=loss, **pair))
        for branch in BRANCHES:
            a, b, s = (get(f"{space}_{k}_{branch}_l2") for k in LOSSES)
            pair = _pair(a*(7/8), b/8, s, get(f"{space}_jg_{branch}_cos"))
            tables["pairs"].append(dict(**info, comparison="joint_grip", loss_or_path=branch, **pair))
        # The four terms keep signs and share the complete window denominator.
        mixed = dict(**info, total=float(get(f"{space}_total_dot").mean()),
                     qj_dj=float(get(f"{space}_joint_dot").mean() * (49/64)),
                     qg_dg=float(get(f"{space}_grip_dot").mean() / 64))
        for j, g, term in (("query", "direct", "qj_dg"), ("direct", "query", "qg_dj")):
            cos = get(f"{space}_jg_{j}_{g}_cos")
            value = get(f"{space}_joint_{j}_l2") * get(f"{space}_grip_{g}_l2")
            mixed[term] = float((value * np.nan_to_num(cos)).mean() * (7/64))
            mixed[term + "_cos"] = _avg(cos)
        tables["mixed"].append(mixed)
    if steps:
        for loss, fm in zip(LOSSES, FM):
            mse = get(fm + "_h").mean(0)
            for axis in ("h", "slot"):
                signals = [get(f"t_{loss}_{k}_{axis}").T
                           for k in ("query_l2", "direct_l2", "sum_l2", "cos")]
                for step, vectors in enumerate(zip(*signals), 1):
                    row = dict(**group, axis=axis, step=step, loss=loss,
                               fm_mse=float(mse[step-1]) if axis == "h" else None, **_pair(*vectors))
                    tables["steps"].append(row)


def summarize(tables, c, meta, task, mode, seed, by_phase):
    n = len(meta["split"])
    for split in np.unique(meta["split"]):
        keep = meta["split"] == split
        phases = np.unique(meta["phase"][keep]).tolist() if by_phase else []
        for phase in [None, *phases]:
            sel = keep if phase is None else keep & (meta["phase"] == phase)
            for i, tau in enumerate(TAU):
                group = dict(task=task, mode=mode, seed=seed, split=split, tau=float(tau),
                             phase=phase, windows=int(sel.sum()),
                             episodes=len(np.unique(meta["episode"][sel])))
                _summarize(tables, c, np.flatnonzero(sel) + i*n, group, steps=phase is None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("primary", type=Path)
    parser.add_argument("--shared", type=Path, help="defaults to primary/../../shared")
    parser.add_argument("--features", type=Path, help="optional matching full B grid directory")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--tasks", nargs="+", default=["draw", "dispense", "recog07"])
    parser.add_argument("--modes", nargs="+", choices=tuple(ROUTES), default=list(ROUTES))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--by-phase", action="store_true", help="also split window summaries by phase")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("refusing to overwrite existing output")
    shared = args.shared or args.primary.parent.parent / "shared"
    tables = {k: [] for k in ("fm", "pairs", "mixed", "steps")}
    audits = []
    for task in args.tasks:
        index = _index(shared / task / "windows.csv")
        for mode in args.modes:
            for seed in args.seeds:
                path = args.primary / task / f"{mode}_s{seed}.npz"
                c, meta, audit = read_grid(path, index, mode, args.features)
                summarize(tables, c, meta, task, mode, seed, args.by_phase)
                audits.append(audit)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.out / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (args.out / "audit.json").open("x") as f:
        json.dump(dict(files=audits, tables={k: len(v) for k, v in tables.items()},
                       analyzer=_digest(Path(__file__))), f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Validated {len(audits)} gradient files in {args.primary}")


if __name__ == "__main__":
    main()
