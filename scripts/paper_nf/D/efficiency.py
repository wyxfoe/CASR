"""Recompute the frozen development latency tables without invoking a policy.

Run with the repository and scripts on PYTHONPATH, e.g.
python -m paper_nf.D.efficiency --results docs/results --out "$NEW"
Add --runs "$ARCHIVE" to reconcile the same output against original receipts.

local_plan measures synchronized Worker.plan after CPU packing (20 warmups,
100 trials). Independent device-resident component wall times overlap.
velocity20 includes retrieval. No clock isolates retrieval alone. Online
percentiles pool complete requests including packing and first calls.
The worker clock is nested in the client clock. Never sum them. Outer wall
residuals are per-request means, not network or rendering measurements.
An empty field denotes unavailable or inapplicable data, never a zero.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from adaptive_audit.core import TM, UNI, check, digest, matches, parse
from adaptive_audit.latency import reduce_phase
from adaptive_wall_time import compile_costs

from . import receipts
from .common import checked, hashes, keyed, seal, table, write_csv, write_json
from .external import SOURCES, baselines
from .receipts import compare

ADAPTIVE = "adaptive_20261229_013742"
MANIFEST = "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b"
LOCAL = {TM: ("V", "D", "IS", "Full", "DPX"), UNI: ("V", "D", "Full", "NF")}
LIMIT = {TM: 200., UNI: 8000/60}
CLOCKS = ("compute_ms", "roundtrip_ms", "pack_ms", "client_ms")


def plan_stats(stats):
    return {name+"_ms": stats[name] for name in ("p50", "p95", "maximum")} | {
        field: stats[field] for field in ("n", "deadline_ms", "over_deadline")}


def pair(prefix, stats):
    return {f"{prefix}_{key}_ms": stats[key] for key in ("p50", "p95")}


def verify_sample(raw, phase, reference, task):
    local = phase == "local_plan"
    budget = LIMIT[task] if local else None
    result = reduce_phase(raw, raw["summary"], 20, 100, budget)
    compare(reference, result)
    return result


def isolated(root, models, cold, steady, lease):
    expected = {(t, m) for t, modes in LOCAL.items() for m in modes}
    check(keyed(cold, "task", "mode").keys() == expected, "isolated cohort")
    refs = keyed(steady, "task", "mode", "phase")
    devices, cohorts = set(), defaultdict(set)
    for row in cold:
        task, mode = row["task"], row["mode"]
        model = models[task, mode, "0"]
        name = f"timing_{task}_{mode}.json.gz"
        data = gzip.decompress((root / "data" / name).read_bytes())
        check(hashlib.sha256(data).hexdigest() == row["timing_sha256"], "replay hash")
        raw = parse(data)
        matches(raw, dict(run_id=ADAPTIVE, task=task, mode=mode, seed=0, batch=1,
                          warmup=20, repeats=100, revision=lease["revision"],
                          package_sha256=lease["package_sha256"]), "isolated protocol")
        env = raw["environment"]
        matches(env, dict(device="NVIDIA H200", matmul="high", policy_autocast=False), "precision")
        devices.add(env["uuid_sha256"])
        check(len(raw["flow_times"]) == 20 and
              np.allclose(raw["flow_times"], np.arange(20)/20, rtol=0, atol=1e-7), "flow clock")
        episode, t = (1201007, 52) if task == TM else (83, 16)
        matches(raw["steady_input"], dict(episode=episode, t=t, length=min(t, 31)), "sample")
        inputs = raw["input_sha256"]
        matches(inputs, {"model.pt": model["checkpoint_sha256"], "complete.json": model["cache_sha256"],
                         "completed.json": model["receipt_sha256"]}, "weights and cache")
        matches(raw["training"], dict(git=model["git"], config_hash=model["config_hash"],
                                      stats_sha256={k: model["stats_"+k] for k in ("cm", "cs", "ym", "ys")}),
                "training protocol")
        fields = ("task", "seed", "revision", "environment", "source_sha256", "steady_input",
                  "warmup", "repeats")
        cohort = digest([{k: raw[k] for k in fields}, inputs["replay.npz"]])
        cohorts[task].add(cohort)
        params = int(model["active_tensor_numel"])
        matches(raw["policy_parameters"], dict(total=params, trainable=params), "active parameters")
        compare(row, dict(seed=0, cohort=cohort, params=params, warmup=20, repeats=100,
                          cold_start_ms=raw["cold_start_ms"],
                          first_plan_ms=raw["initial_plans"][0]["wall_ms"],
                          cuda_init_ms=raw["cuda_init_ms"], load_sensors_ms=raw["load_sensors"]["wall_ms"],
                          load_policy_ms=raw["load_policy"]["wall_ms"]))
        components = raw["components"]
        expected_phases = {"current", "past", "sensors", "model", "velocity20"}
        if mode != "V":
            expected_phases.add("touch")
        check(components.keys() == expected_phases, "encoder and velocity phases")
        local = verify_sample(raw["local_plan"], "local_plan", refs.pop((task, mode, "local_plan")), task)
        result = dict(task=task, group="fixed_input", mode=mode, origin=ADAPTIVE, clock="local_plan",
                      status="reused", train_seeds="0", device="H200", active_params=params,
                      batch=1, warmup=20, midpoint_steps=10, **plan_stats(local),
                      peak_allocated_mib=local["peak_allocated_bytes"]/2**20,
                      cold_start_ms=raw["cold_start_ms"], first_plan_ms=row["first_plan_ms"],
                      retrieval_ms=None, retrieval_status="inside_velocity20_no_separate_clock",
                      input_episode=episode, input_t=t, source=f"data/{name}", cohort=cohort)
        for phase in ("current", "past", "touch", "sensors", "model", "velocity20"):
            if phase in components:
                ref = refs.pop((task, mode, phase))
                result.update(pair(phase, verify_sample(components[phase], phase, ref, task)))
        yield result
    check(not refs and len(devices) == 1 and all(len(v) == 1 for v in cohorts.values()),
          "hardware or cohort mismatch")
    yield dict(task=TM, group="fixed_input", mode="NF", origin=ADAPTIVE, clock="local_plan",
               status="pending_user_timing_scope", active_params=models[TM, "NF", "0"]["active_tensor_numel"],
               source="data/models.csv|data/timing_cold.csv")


def online_rows(models, episodes, costs, clocks):
    totals = compile_costs(episodes, costs)
    check(len(episodes) == 660 and sum(int(r["requests"]) for r in episodes) == 67792,
          "incomplete development set")
    for r in episodes:
        key = r["task"], r["mode"], r["seed"]
        check(models[key]["checkpoint_sha256"] == r["checkpoint_sha256"], "wrong model")
    for summary in totals:
        queue, mode = summary["queue"], summary["mode"]
        if mode == "all":
            continue
        task = UNI if queue == "U1" else TM
        params = {models[task, mode, str(i)]["active_tensor_numel"] for i in range(3)}
        check(len(params) == 1, "parameter mismatch across seeds")
        parts = {k: clocks[queue, mode, "all", k] for k in CLOCKS}
        for k, r in parts.items():
            compare(r, dict(episodes=summary["episodes"], requests=summary["requests"]))
            check(int(r["n"])+int(r["missing"]) == summary["requests"], "clock denominator")
            for field in ("n", "missing", "requests", "episodes", "over_deadline"):
                check(sum(int(clocks[queue, mode, str(i), k][field] or 0) for i in range(3)) ==
                      int(r[field] or 0), "seed denominators")
        total, worker = parts["roundtrip_ms"], parts["compute_ms"]
        for item, key in ((total, "roundtrip_ms"), (worker, "worker_ms")):
            compare(item, dict(deadline_ms=LIMIT[task], mean=summary[key], missing=0))
        yield dict(task=task, group=queue, mode=mode, origin=ADAPTIVE, clock="online_roundtrip",
                   status="reused", train_seeds="0|1|2", device="L20 + H200", active_params=params.pop(),
                   batch=1, midpoint_steps=10, episodes=summary["episodes"], **plan_stats(total),
                   **pair("worker", worker), worker_over_deadline=worker["over_deadline"],
                   **pair("pack", parts["pack_ms"]), pack_n=parts["pack_ms"]["n"],
                   **pair("client", parts["client_ms"]), client_n=parts["client_ms"]["n"],
                   worker_mean_ms=summary["worker_ms"], roundtrip_other_mean_ms=summary["roundtrip_other_ms"],
                   control_other_mean_ms=summary["control_other_ms"],
                   outside_control_mean_ms=summary["outside_control_ms"],
                   source="data/online_latency.csv|wall/trials.csv")


def build(results, out, runs=None):
    root = results / ADAPTIVE
    manifest = hashes(checked(root / "SHA256SUMS", MANIFEST))
    files = ["checks/snapshot.json", "wall/trials.csv"]
    files += [f"data/{k}.csv" for k in ("models", "deployment", "leases", "episodes", "archive_index",
                                        "online_latency", "timing_cold", "timing_steady", "timing_issues")]
    files += [f"data/timing_{t}_{m}.json.gz" for t, modes in LOCAL.items() for m in modes]
    for file in files:
        checked(root / file, manifest[file])

    def read(name):
        return table(root / "data" / f"{name}.csv")

    models = keyed(read("models"), "task", "mode", "seed")
    check(all(r["active_tensor_numel"] == r["connected_numel"] == r["params"] == r["trainable"]
              for r in models.values() if r["task"] in LOCAL), "unexpected inactive tensors")
    cold = read("timing_cold")
    check(not read("timing_issues"), "unresolved timing issue")
    lease, = [r for r in read("leases") if r["role"] == "steady_timing"]
    compare(lease, dict(status="exit", exit_code=0, gpu_class="H200"))
    rows = list(isolated(root, models, cold, read("timing_steady"), lease))
    episodes, costs = read("episodes"), table(root / "wall/trials.csv")
    clocks = keyed(read("online_latency"), "queue", "mode", "seed", "clock")
    rows.extend(online_rows(models, episodes, costs, clocks))
    checks = dict(snapshot=manifest["checks/snapshot.json"], isolated_input_files=len(cold),
                  user_nf_offline="user_completed_pending_import",
                  recog07_nf_local="pending_user_timing_scope",
                  private_inputs="not_checked", new_measurements=0)
    if runs is not None:
        runs = runs.resolve(strict=True)
        checks["private_inputs"] = receipts.audit(runs / ADAPTIVE, checks["snapshot"], read("archive_index"),
                                                  episodes, costs, clocks, read("deployment"), cold)
    external = list(baselines(results, runs))
    if runs is not None:
        checks["private_inputs"].update(external_episodes=sum(r["episodes"] for r in external),
                                        external_requests=sum(int(r["n"]) for r in external))
    rows.extend(external)
    check(len(keyed(rows, "origin", "clock", "group", "task", "mode")) == 41, "coverage")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "efficiency.csv", rows)
    sources = {f"{ADAPTIVE}/{k}": manifest[k] for k in files} | SOURCES
    write_csv(out / "timing_sources.csv", [dict(source=k, sha256=v) for k, v in sorted(sources.items())])
    write_json(out / "timing_checks.json", checks)
    seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("docs/results"))
    parser.add_argument("--runs", type=Path, help="optional authorized archive root for per-request audit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.results, args.out, args.runs)
