"""Export D's request and axis tables, plus a ledger of all selected keys."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import io
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import require, sha
from .schedule import SCHEDULE, options, publish, selection, verified
from .trace import MIN_MASS, branches

BASE = ("task", "mode", "seed", "scene", "queue", "key", "t", "executed")
GROUPS = ("agentview_s0", "agentview_s1", "wristview_s0", "wristview_s1")
GATES = ("gf", "gq", "gh")
METRICS = ("action_tv", "action_tv_by_head", "head_tv", "call_tv", "touch_action_tv", "touch_tv_by_head")
CELLS = tuple(f"{name}_{i}" for name in GROUPS for i in range(16))
SOURCES = ("source", "checkpoint_sha256", "receipt_sha256", "packet_sha256")
REQUEST = BASE + GATES + METRICS + GROUPS + CELLS + SOURCES
AXIS = BASE + ("axis", "index") + GATES + GROUPS
LEDGER = BASE + ("source", "events", "status", "response_origin", "near_zero_count", "near_zero_groups",
                 "noise_exact", "target_exact", "gates_exact", "target_max_abs", "gates_max_abs",
                 "issued_target_max_abs", "issued_gates_max_abs", "gf_max_abs", "gq_max_abs", "gh_max_abs",
                 "max_weight_error", "max_sdpa_abs", "max_bound_fraction", "packet_sha256", "audit_sha256")


def pair_tv(weights, axis):
    """Average pairwise TV within matching slices of every other axis."""
    if weights.shape[axis] == 1:
        return None
    w = np.moveaxis(weights, axis, 0)
    i, j = np.triu_indices(len(w), k=1)
    return float(.5 * np.abs(w[i] - w[j]).sum(-1).mean())


def gates(values):
    if values is None:
        return dict.fromkeys(GATES)
    avg = values.reshape(-1, 3).mean(0, dtype=np.float64)
    return {k: None if v == -1 else float(v) for k, v in zip(GATES, avg, strict=True)}


def describe(row, packet_sha256, maps):
    base = {k: row[k] for k in BASE}
    h, g = maps["history"], maps["gates"]
    n = int(row["executed"])
    require(h.shape == (20, 8, n, 64) and g.shape == (20, n, 3)
            and ("touch" in maps) == (row["mode"] != "V"), "wrong mode or prefix")
    pooled = h.mean(1)
    touch = maps.get("touch")
    stats = dict(action_tv=pair_tv(pooled, 1), action_tv_by_head=pair_tv(h, 2),
                 head_tv=pair_tv(h, 1), call_tv=pair_tv(pooled, 0),
                 touch_action_tv=None if touch is None else pair_tv(touch.mean(1), 1),
                 touch_tv_by_head=None if touch is None else pair_tv(touch, 2))
    joint = h.mean((0, 1, 2)).reshape(4, 16)
    mass = joint.sum(-1)
    result = dict(base, **gates(g), **stats, **dict(zip(GROUPS, mass)))
    for i, name in enumerate(GROUPS):
        for j, p in enumerate(joint[i]):
            result[f"{name}_{j}"] = p / mass[i] if mass[i] > MIN_MASS else None
    result.update({k: row[k] for k in SOURCES[:-1]}, packet_sha256=packet_sha256)
    axes = []
    for axis, dim in (("action", 2), ("head", 1), ("call", 0)):
        for index, section in enumerate(np.moveaxis(h, dim, 0)):
            v = g[:, index] if axis == "action" else g[index] if axis == "call" else None
            masses = section.mean((0, 1)).reshape(4, 16).sum(-1)
            axes.append(dict(base, axis=axis, index=index, **gates(v), **dict(zip(GROUPS, masses))))
    return result, axes


def load(meta, row, roots):
    paths = [p / row["key"] / f"t{int(row['t']):03d}" for p in roots]
    matches = [p for p in paths if p.exists()]
    if not matches:
        return None
    require(len(matches) == 1, f"duplicate verified request {row['key']} {row['t']}")
    path, = matches
    header = dict(meta, source=row["source"], kind="natural_verified", conditional_min_mass=MIN_MASS,
                  verifier_sha256=sha(Path(__file__).with_name("verify.py")))
    info = verified(path, header)
    rec = info["request"]
    require(rec["t"] == int(row["t"]) and rec["executed"] == int(row["executed"])
            and rec["events"] == row["events"] and rec["history"] ==
            list(map(int, row["history_source_indices"].split("|")))
            and set(info["files"]) == {"attention.npz"}
            and set(info["checks"]) == set(branches(meta["mode"])), "wrong audit identity")
    exact = {k + "_exact": info["actual_sha256"][k] == rec["outputs"][k]
             for k in ("target", "noise", "gates")}
    require(info["status"] == ("exact" if all(exact.values()) else "replay_mismatch"),
            "inconsistent response status")
    checks = list(info["checks"].values())
    audit = dict(exact, status=info["status"], response_origin=info["response_origin"],
                 near_zero_count=info["near_zero_count"], packet_sha256=info["packet_sha256"],
                 max_weight_error=max(v["max_weight_error"] for v in checks),
                 max_sdpa_abs=max(v["max_abs"] for v in checks),
                 max_bound_fraction=max(v["max_bound_fraction"] for v in checks),
                 audit_sha256=sha(path / "manifest.json"))
    require(audit["max_weight_error"] <= 1e-12 and audit["max_bound_fraction"] <= 1, "failed QKV")
    if info["source"] == "natural_replay":
        diff = info["differences"]
        for k in ("target", "gates"):
            audit[k + "_max_abs"] = diff[k]["max_abs"]
            audit["issued_" + k + "_max_abs"] = diff[k]["issued_max_abs"]
        for k in GATES:
            audit[k + "_max_abs"] = diff["gates"]["max_abs_by_gate"][k]
    with np.load(path / "attention.npz", allow_pickle=False) as z:
        maps = {k: z[k] for k in ("history", "gates", "touch") if k in z}
    return audit, maps


def write_table(path, fields, rows):
    with gzip.GzipFile(filename=str(path), mode="xb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(args):
    requests, axes, ledger = [], [], []
    require(all(not args.out.resolve().is_relative_to(p.resolve()) for p in args.verified),
            "use an independent export directory")
    for meta, rows in selection(args):
        for row in rows:
            if args.source != "all" and (args.source == "reuse") != (row["source"] == "reuse_example"):
                continue
            item = {k: row[k] for k in BASE + ("source", "events")}
            ledger.append(item)
            data = load(meta, row, args.verified)
            if data is None:
                item["status"] = "missing"
                continue
            audit, maps = data
            item.update(audit)
            if audit["status"] != "exact":
                continue
            result, sections = describe(row, audit["packet_sha256"], maps)
            item["near_zero_groups"] = "|".join(name for name in GROUPS if result[name] <= MIN_MASS)
            requests.append(result)
            axes.extend(sections)
    status = Counter(v["status"] for v in ledger)
    require(ledger, "selection contains no requested sources")
    require(args.allow_missing or not status["missing"],
            f"{status['missing']} missing verified inputs, use --allow-missing for a coverage report")
    header = dict(kind="natural_tables", schedule_sha256=SCHEDULE, export_sha256=sha(__file__),
                  planned=len(ledger), exported=len(requests), axis_rows=len(axes), status=dict(status),
                  modes=dict(Counter(r["mode"] for r in requests)), conditional_min_mass=MIN_MASS)
    with publish(args.out, header) as work:
        for name, fields, values in (("requests", REQUEST, requests), ("axes", AXIS, axes),
                                     ("audit", LEDGER, ledger)):
            write_table(work / f"attention_{name}.csv.gz", fields, values)
    print("planned", len(ledger), "exported", len(requests), "axis rows", len(axes), dict(status))
    require(not status["replay_mismatch"], "mismatched replies only appear in the audit table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--verified", nargs="+", type=Path, required=True)
    parser.add_argument("--source", choices=("all", "new", "reuse"), default="all")
    parser.add_argument("--allow-missing", action="store_true", help="list absent requests in the ledger")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
