"""Read-only NF evidence replay. Run with python -m scripts.paper_nf.F.verify."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from .common import (ACT, ADAPTIVE, VT, Key, check, digest, grid, index, key_for, keys_equal,
                     read_csv, read_json, require, unique_fields, write_csv)
from .external import new_act, previous, ready_books
from .frozen import PLAN, external_plan, frozen_inputs, model_key, weights
from .internal import internal
from .statistics_check import aggregate, comparisons, reference_checks

WEIGHTS = ("checkpoint_sha256", "weight_sha256", "weights_sha256")
SUMMARY = ("queue", "task", "mode", "seed", "scenes", "success_num", "success_den", "success_rate")
READY_FIELDS = ("book", "ready_sha256", "job_sha256", "revision", "worker_revision",
                "code_sha256", "native_sha256", "video_sha256", "sensor_index_sha256", "requests")


def check_episode(row, key, ref):
    check(row, key, success=str(ref["success"]))
    for name in WEIGHTS:
        if name in row:
            require(row[name] == ref["checkpoint_sha256"], f"{key} wrong {name}")
    for name in ("receipt_sha256", "trajectory_sha256", "score_sha256", "reset_sha256", "steps"):
        if name in row:
            require(row[name] == str(ref[name]), f"{key} wrong {name}")
    for name in ("attempt", "attempts", "official_valid", "is_closed_loop", "valid"):
        if name in row:
            require(row[name].lower() in ("1", "true"), f"{key} invalid {name}")
    for name in ("retry", "rerun", "replay", "offline"):
        if name in row:
            require(row[name].lower() in ("0", "false"), f"{key} unexpected {name}")
    for name in ("source", "status", "kind", "protocol", "record_type", "evaluation_type"):
        if name in row:
            require(not re.search(r"offline|missing|replay|retry|rerun|duplicate|interrupt|"
                                  r"pending|queued|running|intervention|preview|not_run|"
                                  r"invalid|non_closed",
                                  row[name], re.I), f"{key} non-terminal {name}")
    if "correct_lift" in row and key.queue != "U1" and key.mode in ("NF", "D"):
        require(row["correct_lift"] in (str(ref["correct_lift"]), str(bool(ref["correct_lift"]))),
                f"{key} wrong correct_lift")


def compare_tables(root, audited, summary, models):
    """An exact set comparison precedes every value comparison. Never drop duplicates."""
    per, main = root / "per_episode.csv", root / "main_results.csv"
    receipts = index(read_csv(per, (*Key._fields, "success")), key_for, per.name)
    keys_equal(receipts, audited, per.name)
    for key, row in receipts.items():
        check_episode(row, key, audited[key])

    def group(row):
        return tuple(row[name] for name in SUMMARY[:4])

    reported = index(read_csv(main, SUMMARY), group, main.name)
    expected = index(summary, group, "recalculation")
    keys_equal(reported, expected, main.name)
    for key, ref in expected.items():
        row = reported[key]
        check(row, key, **{name: str(ref[name]) for name in SUMMARY[4:7]})
        rate = float(row["success_rate"])
        require(0 <= rate <= 1 and math.isclose(rate, ref["success_rate"], abs_tol=5e-7, rel_tol=0),
                f"{key} wrong success_rate")
    result = dict(episodes=len(receipts), groups=len(reported),
                  weight_columns=[k for k in WEIGHTS if k in next(iter(receipts.values()))],
                  files={p.name: digest(p) for p in (per, main)})
    manifest = root / "checkpoint_manifest.csv"
    if manifest.exists():
        table = index(read_csv(manifest, ("task", "mode", "seed", "checkpoint_sha256")),
                      model_key, manifest.name)
        keys_equal(table, models, manifest.name)
        for key, row in table.items():
            check(row, key, checkpoint_sha256=models[key]["checkpoint_sha256"])
        result["files"][manifest.name] = digest(manifest)
    return result


def admit(audited, ready, strict):
    expected = set(grid())
    for key in grid(external=True):
        if key.queue == "U1":
            eligible = key.seed == "0"
        else:
            reused = key.queue == "T1" and key.seed == "0"
            eligible = key.mode == ACT and (reused or key.book in ready)
        if eligible:
            expected.add(key)
    keys_equal(audited, expected, "admitted episodes")
    unique_fields(audited.values(), ("receipt_sha256", "trajectory_sha256", "reset_sha256"))
    if strict:
        require(len(ready) == 55 and len(audited) == 730, "incomplete official coverage")


def audit(args):
    results, locked, external = args.results, args.locked, args.external
    packet, run = results / ADAPTIVE, args.runs / ADAPTIVE
    plan, sums, ledger = frozen_inputs(results, locked, run / "control/live_final")
    models, files = weights(args.runs, results, locked, ledger)
    prior, missing, allowed = external_plan(locked, plan, models)
    seals = ready_books(external, allowed, args.strict, args.baseline)
    audited, samples = internal(run, packet, locked, models, sums, ledger)
    internal_count = len(audited)
    audited.update(previous(args.runs, results / VT, prior))
    scenes = index(read_json(packet / "data/scenes.json")["scenes"], lambda r: r["scene"], "scenes")
    ready = []
    for book, seal in seals.items():
        key = allowed[book]
        require(key not in audited, f"{book} attempted reuse")
        audited[key], proof = new_act(external, key, seal, models[key.model], files[key.model],
                                      scenes[int(key.scene)], plan["scenes_sha256"])
        ready.append(proof)
    unique_fields(ready, ("job_sha256", "native_sha256", "ready_sha256"))
    admit(audited, seals, args.strict)
    main = aggregate(audited)
    effects, cases, lifts = comparisons(audited, packet / "data/reset_differences.csv")
    reference_checks(effects, lifts)
    compared = compare_tables(args.tables, audited, main, models) if args.tables else None
    if args.strict:
        require(len(main) == 108 and compared is not None, "strict tables required")
        require(ready_books(external, allowed, True) == seals, "READY set changed during audit")
    counts = Counter(k.model for k in audited)
    checked = [dict(task=k[0], mode=k[1], seed=k[2], checkpoint_sha256=m["checkpoint_sha256"],
                    training_receipt_sha256=m["training_receipt_sha256"], episodes=counts[k],
                    evidence="file_sha256" if k in files else "training_receipt_and_ledger")
               for k, m in sorted(models.items())]
    excluded = [dict(k._asdict(), reason="missing_weight" if k in missing else "pending")
                for k in grid(external=True) if k not in audited]
    require(len(excluded) + len(audited) == 810, "unaccounted external keys")
    status = dict(scope="strict" if args.strict else "partial", plan_sha256=PLAN,
                  ledger_sha256=plan["snapshot"]["sha256"], internal=internal_count,
                  internal_sample=len(samples), historical_external=len(prior),
                  new_act=len(seals), pending=len(allowed)-len(seals), missing_weight=len(missing),
                  admitted=len(audited), models=len(models),
                  main_rows=len(main), tables=compared, bootstrap_seed=20261229, resamples=10000)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("episodes", [audited[k] for k in sorted(audited)]), ("main", main),
                       ("internal_sample", samples), ("contrasts", effects), ("weights", checked),
                       ("excluded", excluded), ("nf_direct_keys", cases),
                       ("nf_direct_lifts", lifts)):
        write_csv(out / f"{name}.csv", rows)
    write_csv(out / "ready.csv", ready, READY_FIELDS)
    (out / "audit.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    checks = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_text(checks)
    (out / "READY").write_text(f"{digest(out / 'SHA256SUMS')}  SHA256SUMS\n")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--partial", action="store_true", help="verify the available sealed subset")
    modes.add_argument("--strict", action="store_true", help="require all 55 seals and both tables")
    for name in ("runs", "locked", "external", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("docs/results"))
    parser.add_argument("--tables", type=Path, help="directory with the two candidate tables")
    parser.add_argument("--baseline", type=Path, help="pin previous seals from ready.csv")
    args = parser.parse_args()
    if args.strict and not args.tables:
        parser.error("--strict requires --tables")
    if args.out.exists():
        parser.error("--out must be a new directory")
    try:
        print(json.dumps(audit(args), sort_keys=True))
    except (ValueError, KeyError, OSError, IndexError, TypeError, csv.Error) as exc:
        parser.exit(1, f"audit failed: {exc}\n")


if __name__ == "__main__":
    main()
