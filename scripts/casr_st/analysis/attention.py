"""CPU reductions of verified natural reads. Raw views and projections never enter the public tables."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.adaptive_audit.core import array_sha
from scripts.paper_nf.E.attention import cases

from .core import (CASES, OLD, PAPER, RESULTS, check, digest, group_by, ident, ints, key, new_output,
                   request_key, rows, seal, under, unique, verified, verify_sums, write)
from .events import EVENTS

SLOTS = ("agentview_s0", "agentview_s1", "wristview_s0", "wristview_s1")
GATES = ("gf", "gq", "gh")
TV = ("action_tv", "action_tv_by_head", "head_tv", "call_tv", "touch_action_tv", "touch_tv_by_head")
CELLS = tuple(f"{name}_{i}" for name in SLOTS for i in range(16))
VERIFY = ("input_verified", "noise_verified", "action_verified", "gates_verified", "qkv_verified")
EPS = 1e-12


def weights(x, executed, size):
    a = np.asarray(x, dtype=np.float64)
    check(a.shape in ((20, 8, executed, size), (20, 8, 16, size)), f"bad attention dimensions {a.shape}")
    check(np.isfinite(a).all() and a.min() >= 0 and np.max(abs(a.sum(-1)-1)) <= 2e-6, "invalid softmax")
    return a[:, :, :executed]


def tv(p, axis=-2):
    """Mean pairwise total variation at fixed values of the remaining axes."""
    x = np.moveaxis(p, axis, -2)
    if x.shape[-2] == 1:
        return None
    i, j = np.triu_indices(x.shape[-2], 1)
    return float(.5 * np.abs(x[..., i, :] - x[..., j, :]).sum(axis=-1).mean())


def conditional(prob):
    values = np.asarray(prob, dtype=float).reshape(4, 16)
    mass = values.sum(axis=1)
    check(abs(mass.sum() - 1) <= 2e-6, "invalid camera-slot total")
    result = dict(zip(SLOTS, mass))
    for name, p, total in zip(SLOTS, values, mass):
        result.update({f"{name}_{j}": value / total if total > EPS else None for j, value in enumerate(p)})
    return result


def gate_mean(gates):
    return {name: float(values.mean()) if (values >= 0).all() else None
            for name, values in zip(GATES, np.moveaxis(gates, -1, 0))}


def summarize(record, history, gates, touch=None):
    n = int(record["executed"])
    check(1 <= n <= 4 and int(record["t"]) > 0, "invalid issued prefix")
    h = weights(history, n, 64)
    z = weights(touch, n, 16) if touch is not None else None
    mode = record["mode"]
    g = np.asarray(gates, dtype=np.float64)
    check(g.shape in ((20, 16, 3), (20, n, 3)) and np.isfinite(g).all(), "gate shape or value")
    for values, enabled in zip(np.moveaxis(g, -1, 0), (mode == "D", mode == "NF", True)):
        check(((values >= 0) & (values <= 1)).all() if enabled else (values == -1).all(), "inactive gate")
    g = g[:, :n]
    base = dict(**ident(key(record)), key=record["key"], t=int(record["t"]), executed=n)
    issued = dict(base, **gate_mean(g), action_tv=tv(h.mean(axis=1)), action_tv_by_head=tv(h),
                  head_tv=tv(h, 1), call_tv=tv(h.mean(axis=1), 0),
                  touch_action_tv=tv(z.mean(axis=1)) if z is not None else None,
                  touch_tv_by_head=tv(z) if z is not None else None, **conditional(h.mean(axis=(0, 1, 2))))
    details = []
    for axis, dimension, gate_dim in (("action", 2, 1), ("head", 1, None), ("call", 0, 0)):
        for index in range(h.shape[dimension]):
            sub = np.take(h, index, axis=dimension)
            probs = sub.mean(axis=(0, 1))
            gates_at = dict.fromkeys(GATES) if gate_dim is None else gate_mean(np.take(g, index, axis=gate_dim))
            details.append(dict(base, axis=axis, index=index, **gates_at,
                                **dict(zip(SLOTS, probs.reshape(4, 16).sum(1)))))
    return issued, details


def examples(paper_run, results, requested):
    source = results / PAPER / "attention/tables"
    manifest = verified(source / "manifest.json", "b637b6618023891d11c0be45d85802f7e907bca3e457848d89022f9bd75a489e")
    check(all(digest(source / f) == h for f, h in manifest["files"].items()), "changed example evidence")
    expected = unique(rows(source / "summary.csv"), lambda r: (r["key"], int(r["request_t"])))
    replay = cases(paper_run / "E/probe/packets", paper_run / "M/projections",
                   Path(__file__).resolve().parents[2] / "paper_nf/E/probe.py")
    for meta, r, _, gates, w, _ in replay:
        k = ("NF", 1, meta["scene"], r["t"])
        planned = requested[k]
        check(k in CASES and int(planned["executed"]) == r["executed"]
              and ints(planned["history_source_indices"]) == r["history"]
              and all(meta[field] == planned[field] for field in
                      ("key", "archive_sha256", "checkpoint_sha256", "receipt_sha256")), "example provenance")
        issued, detail = summarize(planned, w["history"], gates, w["touch"])
        ref = expected[meta["key"], r["t"]]
        fields = {f: "issued_"+f for f in (*SLOTS, "gq", "gh")}
        fields.update(action_tv="issued_history_mean_tv", action_tv_by_head="issued_history_head_tv",
                      touch_action_tv="issued_touch_mean_tv", touch_tv_by_head="issued_touch_head_tv")
        check(all(abs(issued[name]-float(ref[col])) < 1e-12 for name, col in fields.items()), "old readout changed")
        if r["t"] == 52:
            check(round(100*issued["agentview_s0"], 2) == {9106: 58.81, 9104: 70.42}[meta["scene"]],
                  "early external mass changed")
        yield k, issued, detail, meta["files"][f't{r["t"]:03}.npz']


def supplemental(index, requested, run):
    by_request = unique(rows(index), request_key)
    check(by_request.keys() <= requested.keys() and not CASES & by_request.keys(), "unplanned or repeated replay")
    for case, group in sorted(group_by(by_request.values(), key).items()):
        m, seed, scene = case
        folder = run / "rollout" / "recog07" / f"{m}_s{seed}" / str(scene)
        signed = verified(folder / "completed.json", requested[request_key(group[0])]["receipt_sha256"])
        packets = verified(folder / "requests.json", signed["sha256"]["requests.json"])
        check(digest(folder / "plans.npz") == signed["sha256"]["plans.npz"], "unsigned gate evidence")
        with np.load(folder / "plans.npz", allow_pickle=False) as plan:
            original = plan["gates"]
        for row in group:
            k = request_key(row)
            t = k[-1]
            planned = requested[k]
            check(all(row[f] == planned[f] for f in ("executed", "checkpoint_sha256", "receipt_sha256"))
                  and all(row[f] in ("1", "true", "True") for f in VERIFY), "unverified replay")
            path = under(index.parent, row["path"])
            check(digest(path) == row["sha256"], "changed attention packet")
            packet = packets[t//4]
            check(packet["t"] == t and packet["executed"] == int(row["executed"])
                  and packet["history_source_indices"] == ints(planned["history_source_indices"])
                  and packet["checkpoint_sha256"] == row["checkpoint_sha256"]
                  and packet["gates_sha256"] == array_sha(original[t//4]), "mismatched observation")
            with np.load(path, allow_pickle=False) as z:
                gates = z["gates"]
                check(("executed" not in z or int(z["executed"]) == packet["executed"])
                      and np.array_equal(gates, original[t//4, :, :gates.shape[1]]), "gate replay mismatch")
                issued, detail = summarize(planned, z["history"], gates, z.get("touch"))
            yield k, issued, detail, row["sha256"]


def extract(history, out, paper_run, results=RESULTS, index=None, adaptive_run=None):
    verify_sums(history)
    requested = unique(rows(history / "replay_requests.csv"), request_key)
    measured = list(examples(paper_run, results, requested))
    check({x[0] for x in measured} == CASES, "missing reference example")
    if index:
        check(adaptive_run, "need original requests to verify replay")
        measured.extend(supplemental(index, requested, adaptive_run))
    summaries, axes = [], []
    for k, summary, details, sha in sorted(measured, key=lambda x: x[0]):
        req = requested[k]
        summaries.append(dict(summary, source=req["source"], checkpoint_sha256=req["checkpoint_sha256"],
                              receipt_sha256=req["receipt_sha256"], packet_sha256=sha))
        axes.extend(details)
    write(out / "attention_requests.csv.gz", summaries)
    write(out / "attention_axes.csv.gz", axes)
    seal(out)


def scene_means(items, fields):
    """Treat each episode equally within scene. Missing measurements stay out of their own mean."""
    scenes = group_by(items, lambda r: int(r["scene"]))
    result = {}
    for f in fields:
        means = []
        for group in scenes.values():
            episodes = group_by(group, key)
            per_ep = [[float(r[f]) for r in values if r[f] not in ("", None)] for values in episodes.values()]
            valid = [mean(v) for v in per_ep if v]
            if valid:
                means.append(mean(valid))
        result[f] = mean(means) if means else None
    return result


def matched_events(selection, observed):
    """Compare natural observations at the same event and seed, before looking at attention."""
    reference = unique((r for r in selection if r["mode"] == "NF"),
                       lambda r: (r["event"], r["seed"], r["scene"]))
    eligible = {"pending_replay", "verified"}
    positions = {"current", "history_only", "neither"}
    for r in selection:
        if r["mode"] == "NF" or r["status"] not in eligible:
            continue
        nf = reference[r["event"], r["seed"], r["scene"]]
        if nf["status"] not in eligible:
            continue
        valid = r["position"] in positions and nf["position"] in positions
        ref, other = observed.get(request_key(nf)), observed.get(request_key(r))
        pair = dict(**ident(key(r)), event=r["event"], t=r["t"], nf_t=nf["t"], executed=r["executed"],
                    nf_executed=nf["executed"], lag_s=(int(r["t"])-int(nf["t"]))/20,
                    same_t=int(r["t"] == nf["t"]), position=r["position"], nf_position=nf["position"],
                    same_position_class=int(r["position"] == nf["position"]) if valid else None,
                    status=r["status"], nf_status=nf["status"], both_verified=int(bool(ref and other)))
        for field in ("action_tv", "head_tv", "call_tv", *SLOTS):
            pair[field] = other[field] if other else None
            pair["nf_" + field] = ref[field] if ref else None
        yield pair


def build(history, source, out):
    verify_sums(source)
    schedule = unique(rows(history / "replay_requests.csv"), request_key)
    selection = list(rows(history / "event_selection.csv"))
    observed = unique(rows(source / "attention_requests.csv.gz"), request_key)
    axes = group_by(rows(source / "attention_axes.csv.gz"), request_key)
    check(CASES <= observed.keys() == axes.keys() <= schedule.keys(), "wrong replay coverage")
    for k, r in observed.items():
        check(all(r[field] == schedule[k][field] for field in
                  ("checkpoint_sha256", "receipt_sha256", "executed", "source", "key")), "changed replay identity")
        check(abs(sum(float(r[f]) for f in SLOTS) - 1) < 2e-6, "wrong mass")
        for slot in SLOTS:
            values = [r[f"{slot}_{i}"] for i in range(16)]
            if float(r[slot]) <= EPS:
                check(not any(values), "near-zero spatial map reported")
            else:
                check(abs(sum(map(float, values))-1) < 1e-6, "wrong conditional distribution")
        check(Counter((a["axis"], int(a["index"])) for a in axes[k]) ==
              Counter((axis, j) for axis, n in (("action", int(r["executed"])), ("head", 8), ("call", 20))
                      for j in range(n)), "missing attention profile")
    matched = {}
    for r in selection:
        if r["status"] != "eligible":
            continue
        item = observed.get(request_key(r))
        r["status"] = "pending_replay" if item is None else "verified"
        if item:
            matched[r["mode"], r["event"], int(r["seed"]), int(r["scene"])] = item
    comparisons = list(matched_events(selection, observed))
    write(out / "attention_matched_events.csv", comparisons)
    summaries, grids, profiles = [], [], []
    for mode in OLD:
        for event in EVENTS:
            local = [r for r in selection if r["mode"] == mode and r["event"] == event]
            counts = Counter(r["status"] for r in local)
            check(len(local) == 60, "wrong event denominator")
            eligible = [observed[request_key(r)] for r in local if r["status"] == "verified"]
            label = dict(mode=mode, event=event)
            shared = [(r, matched["NF", event, int(r["seed"]), int(r["scene"])]) for r in eligible
                      if ("NF", event, int(r["seed"]), int(r["scene"])) in matched]
            paired = [x for x in comparisons if x["event"] == event and x["mode"] == mode]
            known = [x for x in paired if x["same_position_class"] is not None]
            summaries.append(dict(label, planned=len(local), no_event=counts["no_event"],
                                  missing_request=counts["missing_request"], no_history=counts["no_history"],
                                  pending_replay=counts["pending_replay"], verified=len(eligible),
                                  scenes=len({r["scene"] for r in eligible}), matched_nf=len(shared),
                                  matched_nf_same_t=sum(a["t"] == b["t"] for a, b in shared),
                                  eligible_vs_nf=len(paired) if mode != "NF" else None,
                                  eligible_same_t=sum(x["same_t"] for x in paired) if mode != "NF" else None,
                                  known_position_pairs=len(known) if mode != "NF" else None,
                                  same_position_class=sum(x["same_position_class"] for x in known) if known else None,
                                  **{f+"_n": sum(e[f] != "" for e in eligible) for f in (*GATES, *TV)},
                                  **scene_means(eligible, (*GATES, *TV, *SLOTS))))
            for slot in SLOTS:
                valid = [r for r in eligible if float(r[slot]) > EPS]
                fields = [f"{slot}_{j}" for j in range(16)]
                values = scene_means(valid, fields)
                grids.append(dict(label, camera=slot.split("_")[0], time_slot=int(slot[-1]),
                                  eligible=len(eligible), valid=len(valid), near_zero=len(eligible)-len(valid),
                                  scenes=len({r["scene"] for r in valid}),
                                  **{f"cell_{i}": values[f] for i, f in enumerate(fields)}))
            by_axis = group_by((a for r in eligible for a in axes[request_key(r)]),
                               lambda a: (a["axis"], int(a["index"])))
            for (axis, j), group in sorted(by_axis.items()):
                profiles.append(dict(label, axis=axis, index=j, episodes=len(group),
                                     scenes=len({r["scene"] for r in group}),
                                     **scene_means(group, (*GATES, *SLOTS))))
    write(out / "attention_by_event.csv", summaries)
    write(out / "attention_coverage.csv", selection)
    write(out / "attention_spatial.csv", grids)
    write(out / "attention_profiles.csv", profiles)
    write(out / "attention_examples.csv", (observed[k] for k in sorted(CASES)))
    write(out / "attention_example_axes.csv", (a for k in sorted(CASES) for a in axes[k]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "paper-run", "out", "index", "adaptive-run"):
        p.add_argument("--"+name, required=name in ("history", "paper-run", "out"), type=Path)
    args = p.parse_args()
    new_output(args.out)
    extract(args.history, new_output(args.out / "inputs"), args.paper_run,
            index=args.index, adaptive_run=args.adaptive_run)
    build(args.history, args.out / "inputs", args.out)
    seal(args.out)
