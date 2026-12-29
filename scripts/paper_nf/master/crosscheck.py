"""Cross-source checks linking independent audit, action requests and rendered figures."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from paper_nf.B.common import NA, bit, by, check, digest, equal, index, read
from .ledger import ACT, ADAPTIVE


def compare_contrasts(tables, audit):
    effects = index(read(tables / "paired_effects.csv"), "queue", "contrast", "subset", "seed", "metric")
    f = index(read(audit / "contrasts.csv"), "queue", "contrast", "subset", "seed")
    check(len(f) == 112, "missing paired results")
    for k, independent in f.items():
        result = effects[k+("success",)]
        check(independent["scenes"] == result["clusters"], k)
        for name in ("wins", "ties", "losses", "pairs", "excluded_reset",
                     "delta_pp", "ci95_low_pp", "ci95_high_pp"):
            equal(independent[name], result[name], (k, name))
        for name in ("left_num", "right_num"):
            if result["pairs"] == "0":
                check(independent[name] == "0" and result[name] == NA, k)
            else:
                equal(independent[name], result[name], k)
    lifts = index(read(tables / "paired_lifts.csv"), "queue", "contrast", "seed", "lift")
    independent = index(read(audit / "nf_direct_lifts.csv"), "queue", "seed")
    check(len(independent) == 8, "lift groups")
    for (q, seed), data in independent.items():
        for cell, fields in {
            "both": dict(cell_n="both_lift", both_success="both_finish", left_only_success="only_NF_finish",
                         right_only_success="only_D_finish", neither_success="neither_finish"),
            "left_only": dict(cell_n="only_NF_lift", left_only_success="NF_finish_if_only"),
            "right_only": dict(cell_n="only_D_lift", right_only_success="D_finish_if_only"),
            "neither": dict(cell_n="neither_lift"),
        }.items():
            row = lifts[q, "NF-D", seed, cell]
            check(row["pairs"] == data["pairs"] and all(row[a] == data[b] for a, b in fields.items()), (q, seed, cell))
    return len(f), len(independent)


def attention_evidence(tables, history, attention):
    cases = index(read(history / "representative_requests.csv"), "key", "request_t")
    jobs = index(read(tables / "job_ledger.csv"), "book")
    sources = index(read(attention / "sources.csv"), "key", "request_t")
    summary = index(read(attention / "summary.csv"), "key", "request_t")
    actual = by(read(attention / "attention.csv.gz"), "key", "request_t")
    stats = by(read(attention / "checks.csv"), "key", "request_t")
    check(len(cases) == 6 and cases.keys() == summary.keys() == actual.keys() == sources.keys() == stats.keys(),
          "natural request mismatch")
    check(set((e["scene"], int(e["request_t"])) for e in cases.values()) ==
          {("9106", t) for t in (52, 72, 120, 152)} | {("9104", 52), ("9104", 64)}, "modified selection")
    largest = 0
    for k, c in cases.items():
        raw, s, orders = sources[k], summary[k], jobs[k[:1]]
        for name in ("archive_sha256", "receipt_sha256", "checkpoint_sha256", "revision"):
            check(raw[name] == orders[name], (k, name))
        check(c["mode"] == orders["policy"] == "NF" and c["scene"] == raw["scene"] == orders["scene"] and
              c["train_seed"] == raw["train_seed"] == orders["seed"] == "1" and
              c["prediction_sha256"] == raw["target_sha256"] and c["noise_sha256"] == raw["noise_sha256"] and
              bit(c["success"]) == bit(orders["success"]) and s["executed"] == "4", k)
        check(len(stats[k]) == 60 and len(index(stats[k], "call", "memory")) == 60, "SDPA audit")
        largest = max(largest, max(float(x["max_abs"]) for x in stats[k]))
        check(all(int(x["heads"]) == 8 and float(x["scale"]) == .125 and
                  0 <= float(x["max_bound_fraction"]) <= 1 for x in stats[k]), "SDPA accuracy")
        rows = actual[k]
        check([(int(e["call"]), int(e["action"])) for e in rows] ==
              [(i, j) for i in range(20) for j in range(16)], "incomplete action/time grid")
        check(all(bit(e["issued"]) == (int(e["action"]) < 4) and bit(e["history_valid"]) and
                  abs(float(e["tau"])-int(e["call"])/20) < 1e-6 for e in rows), "flow clock")
        for field in ("gq", "gh"):
            values = np.array([float(r[field]) for r in rows]).reshape(20, 16)
            check(np.all((values >= 0) & (values <= 1)), "gates")
            equal(values[:, :4].mean(), s["issued_"+field], field)
        for name, width, labels in (
            ("history", 64, ("agentview_s0", "agentview_s1", "wristview_s0", "wristview_s1")),
            ("touch", 16, ("left", "right")), ("current", 32, ())
        ):
            a = np.array([[float(r[name+"_"+str(i)]) for i in range(width)]
                          for r in rows]).reshape(20, 16, width)
            check(np.all(a >= 0) and np.max(np.abs(a.sum(-1)-1)) < 1e-10, "attention mass")
            if not labels:
                continue
            for prefix, n in (("all", 16), ("issued", 4)):
                block = a[:, :n, :]
                mass = block.mean((0, 1)).reshape(len(labels), -1).sum(axis=1)
                for label, val in zip(labels, mass):
                    equal(val, s[prefix+"_"+label], (k, label))
                # Independent TV calculation across the query positions at fixed flow time.
                diffs = [np.abs(block[:, j]-block[:, i]).sum(-1).mean()/2 for j in range(n) for i in range(j)]
                equal(np.mean(diffs), s[prefix+"_"+name+"_mean_tv"], "position variation")
    return dict(requests=len(cases), sdpa=360, largest_readout_error=largest, action_rows=1920)


def verify_figures(tables, summary_dir, audit):
    main = index(read(tables / "main_results.csv"), "queue", "mode", "seed")
    bars = index(read(summary_dir / "success.csv"), "panel", "mode")
    check(len(bars) == 20, "missing plotted bars")
    for b in bars.values():
        ref = main[b["queue"], b["mode"], b["seed"]]
        check(ref["success_num"] == b["num"] and ref["success_den"] == b["den"], "bar mislabelled")
        equal(float(ref["success_rate"])*100, b["percent"], "bar height")
    keys = index(read(audit / "nf_direct_keys.csv"), "queue", "scene", "seed")
    plot = index(read(summary_dir / "paired_lifts.csv"), "queue", "scene", "seed")
    check(plot.keys() == keys.keys() and len(keys) == 60, "lift pairs")
    for k, r in plot.items():
        for m in ("NF", "D"):
            check(r[m+"_success"] == keys[k][m] and r[m+"_correct_lift"] == keys[k][m+"_lift"], k)
    return dict(success_bars=len(bars), lift_cells=2*len(keys))


def external_review(tables, reference, frozen):
    rows = read(tables / "per_episode.csv")
    episodes = index([r for r in rows if r["protocol_id"] != ADAPTIVE] +
                     read(frozen / "rgb_reference.csv"), "queue", "mode", "seed", "scene")
    old = index(read(reference / "per_episode.csv"), "queue", "method", "seed", "scene")
    check(len(old) == 35, "old native coverage")
    for k, e in old.items():
        r = episodes[k]
        check(r["steps"] == e["steps"] and r["success"] == e["success"] and
              r["checkpoint_sha256"] == e["weights_sha256"], k)
        if e["cohort"] == "VT":
            check(r["trajectory_sha256"] == e["trajectory_sha256"], k)
    # Normalize only the task spelling, never the policy type or seed.
    models = index(read(tables / "checkpoint_manifest.csv"), "task", "mode", "seed")
    count = 0
    for e in read(reference / "checkpoint_manifest.csv"):
        if e["cohort"] != "VT":
            continue
        k = (e["task"] if e["task"] == "recog07" else "univtac_grasp_classify", e["method"], e["seed"])
        m = models[k]
        check(e["weights_sha256"] == m["checkpoint_sha256"] and
              e["config_sha256"] == m["config_hash"] and e["uses_touch"] == "1" and e["streams"] == "4" and
              e["split_sha256"] == m["split_sha256"] and e["state_dim"] == m["input_dim"], k)
        count += 1
    check(count == 5, "different VT model count")
    return dict(old_native=len(old), tactile_weights=count)


def timing_review(tables, clocks):
    rows = read(tables / "efficiency.csv")
    old = read(clocks / "efficiency.csv")
    for a, b in zip(rows, old):
        check(all(a[k] == (b[k] or NA) for k in b), "clock disagreement")
    check(len(rows) == len(old)+2 == 43, "clock coverage")
    extra = rows[len(old):]
    check({r["group"] for r in extra} == {"T1", "T2"} and all(r["mode"] == ACT for r in extra), "ACT clocks")
    check(sum(int(r["episodes"]) for r in extra) == 55, "new timing population")
    return dict(archived_rows=len(old), new_rows=len(extra), new_calls=sum(int(r["n"]) for r in extra))


def run(root):
    tables, audit = root / "tables", root / "audit"
    status = json.loads((tables / "manifest.json").read_text())
    check(status["status"] == "terminal", "partial output")
    compared = json.loads((audit / "audit.json").read_text())
    check(compared["admitted"] == 730 and compared["pending"] == 0 and compared["new_act"] == 55
          and compared["internal_sample"] == 18 and compared["tables"]["groups"] == 108, "independent audit")
    for name, sha in compared["tables"]["files"].items():
        check(digest(tables / name) == sha, name)
    contrasts, groups = compare_contrasts(tables, audit)
    return dict(contrasts=contrasts, paired_lift_groups=groups,
                attention=attention_evidence(tables, root / "timeline/history", root / "attention/tables"),
                figures=verify_figures(tables, root / "figures", audit),
                external=external_review(tables, root / "external", root / "inputs"),
                timing=timing_review(tables, root / "timing"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    print(json.dumps(run(p.parse_args().root), indent=2, sort_keys=True))
