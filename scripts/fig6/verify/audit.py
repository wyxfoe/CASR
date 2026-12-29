"""Audit an assembled, private Fig. 6 source directory independently of its drawing code."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .common import (TIMES, arrays, by_key, check, checksum_list, cpu_only, digest, load, output_csv,
                     output_json, reference, rows, safe_child, seal)
from .contrasts import MODES, allowed, close, estimates, mean, validate_table, verify_tables
from .observations import calibration, sealed, track_check
from .readouts import CLOCK, review


def gates_from_trace(key, t, mode, is_source, observed, g, job_id, original, exported):
    for i, tau in enumerate(CLOCK):
        sub = "midpoint" if i % 2 else "start"
        stamp = float(tau) if observed else None
        exported[key, str(t), mode, str(i)] = dict(
            step=i // 2, phase=sub, action_positions="0-3", tau_logged=stamp, tau_from_integrator=float(tau),
            gate_source="source_receipt" if is_source else "cross_forward", clock="logged" if observed else "derived",
            g_h=mean(g[i, :4, 2]), g_q=mean(g[i, :4, 1]) if mode == "NF" else None,
            g_h_all16=mean(g[i, :, 2]), g_q_all16=mean(g[i, :, 1]) if mode == "NF" else None)
        if is_source:
            for j in range(16):
                original[job_id, str(i), str(j)] = dict(step=i // 2, substep=sub, measured_tau=stamp,
                                                        g_q=float(g[i, j, 1]) if mode == "NF" else "N/A",
                                                        g_h=float(g[i, j, 2]))


def assess(root, job, row, tr, source, packet, info):
    key, jid = job["archive_key"], job["job_id"]
    where = root / "03_attention"
    full = where / jid
    prefix = where / "partial" / jid
    n = 16 if full.is_dir() else 4 if prefix.is_dir() else 0
    true_source = job["role"] == "self"
    need = {"rgb"} if job["replay_mode"] == "V" else {"rgb", "touch"}
    missing = "|".join(sorted(need - packet.keys()))
    check(all(row[k] == v for k, v in job.items()) and row["input_ready"] == str(not missing)
          and row["missing_input"] == missing and row["source_receipt_sha256"] == tr["receipt_sha256"]
          and row["packet_sha256"] == info["packet_sha256"]
          and row["input_manifest_sha256"] == digest(root / "02_inputs" / key / "manifest.json")
          and row["available_positions"] == str(n) and row["prefix_preview_only"] == str(n == 4)
          and (row["status"] == "complete") == (n == 16)
          and (row["status"] == "missing_input") == bool(missing), "replay ledger " + jid)
    if not n:
        check(not row["sdpa_max_abs"] and not row["source_response_exact"], "result without trace")
        return None, None, [], None
    folder = full if n == 16 else prefix
    meta, reduced, diagnostics = review(folder, job, n, source, packet)
    check(row["full_reuse"] == str(n == 16 and meta["origin"] == "cache") and
          (not true_source or row["source_response_exact"] == "True"), "capture status")
    close(row["sdpa_max_abs"], max(r["max_abs"] for r in diagnostics), "readout maximum")
    check(abs(float(row["sdpa_max_fraction"]) - max(r["max_bound_ratio"] for r in diagnostics)) < 1e-8,
          "ratio discrepancy across FP64 summation orders")
    return meta, reduced, diagnostics, arrays(folder / meta["trace_file"])["gates"]


def sources_and_ledgers(root):
    data = root / "06_data"
    input_meta = sealed(data / "inputs")
    frames = by_key(rows(data / "inputs/frames.csv"), "archive_key", "t", "view")
    check(len(frames) == 13 * 40 * 4, "incomplete image audit")
    sealed(data / "replay_audit", "metadata.json")
    audit = data / "independent/sources"
    indices = checksum_list(audit / "SHA256SUMS", (audit / "READY").read_text().split()[0])
    for name, sha in indices.items():
        check(digest(safe_child(audit, name)) == sha, "changed independent source audit")
    sources = by_key(rows(audit / "source_requests.csv"), "archive_key", "t")
    clocks = by_key(rows(audit / "source_clocks.csv"), "archive_key")
    prior = by_key(rows(data / "replay_audit/source_requests.csv"), "archive_key", "request_t")
    check(len(sources) == 39 and len(clocks) == 13 and sources.keys() == prior.keys(), "source key sets")
    for k, r in sources.items():
        fields = ("scene", "train_seed", "source_mode", "state_sha256", "length_sha256",
                  "rgb_sha256", "touch_sha256", "noise_sha256", "gates_sha256")
        check(all(r[name] == prior[k][name] for name in fields) and
              prior[k]["target_sha256"] == r["prediction_sha256"] and
              prior[k]["config_hash"] == clocks[k[0],]["config_hash"], "source discrepancy")
    stored = data / "replay_status"
    ledger = sealed(stored, "metadata.json")
    results = by_key(rows(stored / "jobs.csv"), "job_id")
    for filename, expected in (("missing", {k for k in results if results[k]["status"] != "complete"}),
                               ("resume", {k for k in results if results[k]["status"].startswith("awaiting_")})):
        subset = by_key(rows(stored / (filename + ".csv")), "job_id")
        check(expected == subset.keys() and all(subset[k] == results[k] for k in subset), "restart list")
    return input_meta, frames, sources, clocks, ledger, results


def aggregate(diagnostics):
    if not diagnostics:
        return {}
    totals = {k: sum(d[k] for d in diagnostics) for k in ("weights", "readout_elements")}
    maxima = {k: max(d[k] for d in diagnostics) for k in ("row_sum_error", "max_abs", "max_bound_ratio",
                                                           "probability_abs_error")}
    return dict(banks=len(diagnostics), **totals, **maxima)


def verify(root, out, figures=None):
    cpu_only()
    check(not out.exists(), "choose a new audit output directory")
    tracks, requests, jobs, weights = reference(root / "00_index/reference")
    calibration(root, weights)
    inputs, frames, source, clock, ledger, entries = sources_and_ledgers(root)
    check(set(entries) == {(row["job_id"],) for row in jobs}, "job coverage")
    keys = by_key(jobs, "archive_key", "request_t", "replay_mode")
    recorded, plotted, records = {}, {}, {}
    quality, summaries, counts, roster = [], [], Counter(), []
    for tr in tracks:
        k = tr["archive_key"]
        weight = weights[tr["source_mode"], tr["train_seed"]]
        check(inputs["annotation_sha256"][k] == digest(root / "02_inputs" / k / "roi.json"), "ROI seal")
        packets, places, reason, stats = track_check(root, tr, source, clock[k,], weight, frames)
        counts.update(stats)
        track = dict(archive_key=k, scene=tr["scene"], train_seed=tr["train_seed"], source_mode=tr["source_mode"],
                     tick=tr["first_touch_tick"], **stats, roi_reason=reason)
        for t, (packet, info) in packets.items():
            captures, reduced = {}, {}
            check(requests[k, str(t)]["visible_past"] == source[k, str(t)]["visible_past"], "frozen visibility")
            for mode in MODES:
                job = keys[k, str(t), mode]
                jid, is_source = job["job_id"], job["role"] == "self"
                meta, vectors, diag, gates = assess(root, job, entries[jid,], tr, source[k, str(t)], packet, info)
                if meta:
                    counts["complete" if meta["complete"] else "prefix"] += 1
                    if meta["complete"]:
                        counts[meta["origin"]] += 1
                    captures[mode], reduced[mode] = meta, vectors
                    quality.extend(diag)
                if is_source or meta:
                    gates_from_trace(k, t, mode, is_source, bool(meta), packet["gates"] if is_source else gates,
                                     jid, recorded, plotted)
                track[mode + "_positions_" + str(t)] = meta["n_positions"] if meta else 0
            pair = allowed(captures)
            counts["paired"] += int(pair)
            track["pair_" + str(t)] = int(pair)
            records[k, t] = (captures, reduced, places[t])
        counts["paired_tracks"] += int(all(track["pair_" + str(t)] for t in TIMES))
        roster.append(track)
    for name, key in (("complete", "complete"), ("prefix", "prefix_only"), ("paired", "complete_pairs"),
                      ("input_both", "common_inputs"), ("input_self", "source_inputs"),
                      ("cache", "complete_cache"), ("forward", "complete_forward")):
        check(counts[name] == ledger[key], "incorrect denominator " + name)
    count_gates = validate_table(root / "06_data/replay_status/archived_gates.csv.gz",
                                 ("job_id", "call", "position"), recorded)
    tables, balanced, temporal, requests_main = estimates(tracks, records)
    figures = figures or root / "06_data/fig6"
    verified = verify_tables(figures, tables, balanced, records, plotted)
    for key, pct in (("T_353", 58.81), ("T_285", 70.42)):
        item, = [r for r in requests_main if r["archive_key"] == key and r["request_t"] == 52]
        check(item["NF_positions"] == 16 and round(100 * item["NF_E"], 2) == pct, "original E index check")
    for index, values in balanced.items():
        est, phase, end, scope, scene, seed, mode, metric, population = index
        if est == "main" and metric in ("source_E", "NF_minus_V_E", "tv64", "tv_early"):
            summaries.append(dict(phase=phase, end_t=end, scope=scope, scene=scene, train_seed=seed,
                                  source_mode=mode, metric=metric, population=population, **values))
    counts.update(tracks=len(tracks), requests=len(requests), planned_keys=len(keys),
                  recorded_gate_positions=count_gates, missing=len(keys) - counts["complete"])
    totals = {k: counts[k] for k in sorted(set(counts) | {"forward", "cache", "complete", "prefix"})}
    report = dict(counts=totals, jobs_by_state=dict(Counter(v["status"] for v in entries.values())),
                  tables_checked=verified, all_readouts=aggregate(quality),
                  complete_only=aggregate([row for row in quality if row["positions"] == 16]),
                  prefix_only=aggregate([row for row in quality if row["positions"] == 4]),
                  accepted_source_trace_max_abs=dict(gates=0, noise=0, prediction=0),
                  source_actions_checked="byte-identical stored predictions for verified source traces",
                  model_calls_by_audit=0, paired_unit="one recorded trajectory")
    out.mkdir(parents=True)
    for name, data in (("readouts", quality), ("coverage", roster), ("within_source", temporal),
                       ("hierarchy", summaries), ("requests", requests_main)):
        output_csv(out / (name + ".csv"), data)
    output_json(out / "summary.json", report)
    seal(out)
    return report


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", required=True, type=Path)
    arg.add_argument("--out", required=True, type=Path)
    arg.add_argument("--figures", type=Path, help="Optional alternate 06_data/fig6 directory")
    args = arg.parse_args()
    print(json.dumps(verify(args.root, args.out, args.figures), ensure_ascii=False, indent=2))
