"""Reduce recorded, synchronized durations. This module cannot run a benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.adaptive_audit.rollouts import noise_digest

from .core import (ADAPTIVE, CURRENT, MODES, OLD, PAPER, PARAMS, RESULTS, TASK, check, digest, fingerprint,
                   group_by, key, new_output, parent, read_json, rows, seal, sha, under, unique, verify_sums,
                   write)
from .current import SCOPE
from .native import validate_variant

LOCAL = ("V", "D", "NF_CUR", "V_SHORT", "NF_SHORT", "NF")
# Paired episode 1201007 sampled at steps 0, 4 and 52. The Short tape
# was reconstructed separately from the same continuous recording.
REPLAY = {"long": "45c48acd29644d712def7bbfb91451ffea15aab379bb8692dbfb4f90be2ddcc6",
          "short": "737f8c8184f4b65fb1eebe7ebc6b767ce0758b545951dc9a4009ce550e6962a3"}
PHASES = ("current", "past", "touch", "sensors", "model", "velocity20")
DEADLINE = 200.
NAMES = dict(V="Vision", D="Direct", NF_CUR="CASR-Current", V_SHORT="Vision-Short",
             NF_SHORT="CASR-Short", NF="CASR")
SIGNATURE = "Worker.plan: packed CPU pixels/pads/state through CPU action, gates and noise"


def distribution(values):
    x = np.asarray(values, dtype=float)
    check(x.ndim == 1 and x.size and np.isfinite(x).all() and x.min() >= 0, "invalid duration")
    p50, p95 = np.percentile(x, [50, 95], method="linear")
    return dict(n=len(x), p50_ms=float(p50), p95_ms=float(p95), maximum_ms=float(x.max()),
                deadline_ms=DEADLINE, over_deadline=int(np.count_nonzero(x > DEADLINE)))


def local_data(raw, model, mode, source):
    """Keep only public timing fields and a cohort digest, no machine or filesystem identifiers."""
    check(mode in LOCAL and raw["mode"] == mode and raw["task"] == TASK and raw["seed"] == 0
          and raw["batch"] == 1 and raw["warmup"] >= 20 and raw["repeats"] >= 100, "timing protocol")
    env, inputs, training = raw["environment"], raw["input_sha256"], raw["training"]
    validate_variant(raw, mode)
    check(env["device"] == "NVIDIA H200" and env["matmul"] == "high" and env["policy_autocast"] is False
          and sha(env["uuid_sha256"]) and raw["scope"] == SIGNATURE and
          np.allclose(raw["flow_times"], np.arange(20)/20, atol=1e-7, rtol=0), "device, precision or boundary")
    check(raw["steady_input"] == dict(episode=1201007, t=52, length=31)
          and inputs["model.pt"] == model["checkpoint_sha256"] and inputs["complete.json"] == model["cache_sha256"]
          and inputs["completed.json"] == model["receipt_sha256"] and training["git"] == model["git"]
          and training["config_hash"] == model["config_hash"]
          and training["stats_sha256"] == {k: model["stats_"+k] for k in ("cm", "cs", "ym", "ys")}
          and int(model["params"]) == raw["policy_parameters"]["trainable"] == PARAMS[parent(mode)],
          "timing model or input mismatch")
    tape = "short" if mode.endswith("_SHORT") else "long"
    check(inputs["replay.npz"] == REPLAY[tape] and sha(inputs["sensor.pt"])
          and ("sensor_sha256" not in model or inputs["sensor.pt"] == model["sensor_sha256"]),
          "wrong timing tape or sensor")
    initial = raw["initial_plans"]
    check([r["t"] for r in initial] == [0, 4, 52] and all(
          r["episode"] == 1201007 and r["length"] == min(r["t"], 31)
          and r["noise_sha256"] == noise_digest(TASK, 1201007, r["t"]) and sha(r["target_sha256"]) for r in initial),
          "first plan clock or paired draw")
    sample, = [r for r in initial if r["t"] == 52 and r["episode"] == 1201007]
    cohort = fingerprint([env["uuid_sha256"], env["matmul"], env["policy_autocast"], env["torch"], env["cuda"],
                          raw["scope"], raw["steady_input"], inputs["sensor.pt"], sample["noise_sha256"]])
    cold = dict(mode=mode, source=source, device="H200", batch=1, warmup=raw["warmup"], n=raw["repeats"],
                active_params=raw["policy_parameters"]["trainable"], checkpoint_sha256=model["checkpoint_sha256"],
                input_episode=1201007, input_t=52, noise_sha256=sample["noise_sha256"], cohort=cohort,
                replay_sha256=inputs["replay.npz"], sensor_sha256=inputs["sensor.pt"],
                matmul=env["matmul"], policy_autocast=int(env["policy_autocast"]),
                cold_start_ms=raw["cold_start_ms"], first_plan_ms=initial[0]["wall_ms"])
    check(0 < cold["first_plan_ms"] <= cold["cold_start_ms"] and np.isfinite(cold["cold_start_ms"]),
          "invalid cold-start clock")
    phases = {"local_plan": raw["local_plan"], **raw["components"]}
    expected = {"local_plan", "current", "sensors", "model", "velocity20"}
    if parent(mode) != "V":
        expected.add("touch")
    if mode not in CURRENT:
        expected.add("past")
    check(expected <= phases.keys() and phases.keys() <= {"local_plan", *PHASES}, "missing timing phase")
    samples = []
    for phase, d in phases.items():
        check(len(d["warmup"]) == raw["warmup"] and len(d["steady"]) == raw["repeats"], "short timing trace")
        for i, row in enumerate(d["steady"]):
            samples.append(dict(mode=mode, phase=phase, i=i, wall_ms=row["wall_ms"], cuda_ms=row.get("cuda_ms"),
                                peak_allocated_bytes=row["peak_allocated_bytes"]))
        stats = distribution([e["wall_ms"] for e in d["steady"]])
        if "summary" in d:
            check(all(abs(d["summary"]["wall_ms"][k]-stats[k+"_ms"]) < 1e-8 for k in ("p50", "p95")),
                  "wrong synchronized percentiles")
    return cold, samples


def extract(source, out, index=None, results=RESULTS):
    verify_sums(source)
    models = {r["mode"]: r for r in rows(source / "models.csv") if r["seed"] == "0"}
    supplied = unique(rows(index), lambda r: r["mode"]) if index else {}
    check(supplied.keys() <= set(LOCAL), "non-Cap Retrieval timing mode")
    old = results / ADAPTIVE
    verify_sums(old, "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b",
                [f"data/timing_recog07_{mode}.json.gz" for mode in ("V", "D")])
    metadata, samples = [], []
    for mode in LOCAL:
        if mode in supplied:
            r = supplied[mode]
            path = under(index.parent, r["path"])
            check(digest(path) == r["sha256"] and r["exclusive"] in ("1", "true", "True"),
                  "unsealed or concurrent timing")
            name = "controller"
        elif mode in ("V", "D"):
            path = old / f"data/timing_recog07_{mode}.json.gz"
            name = "adaptive"
        else:
            continue
        cold, data = local_data(read_json(path), models[mode], mode, name)
        metadata.append(dict(cold, evidence_sha256=digest(path)))
        samples.extend(data)
    write(out / "cold.csv", metadata)
    write(out / "steady.csv.gz", samples)
    seal(out)


def distribution_row(mode, clock, group, status, **extra):
    row = dict(task=TASK, mode=mode, clock=clock, group=group, status=status, source=None, device=None,
               active_params=PARAMS[parent(mode)], batch=1, warmup=None, midpoint_steps=10, input_episode=None,
               input_t=None, cohort=None, replay_sha256=None, sensor_sha256=None, matmul=None,
               policy_autocast=None, cold_start_ms=None, first_plan_ms=None, peak_allocated_mib=None,
               n=None, p50_ms=None, p95_ms=None, maximum_ms=None, deadline_ms=200, over_deadline=None,
               retrieval_ms=None, retrieval_status="inside_velocity20_no_separate_clock",
               **{f"{phase}_{metric}": None for phase in PHASES for metric in ("p50_ms", "p95_ms")})
    row.update(extra)
    return row


def fixed_rows(timing, models):
    verify_sums(timing)
    cold = unique(rows(timing / "cold.csv"), lambda r: r["mode"])
    samples = group_by(rows(timing / "steady.csv.gz"), lambda r: r["mode"])
    check(cold.keys() == samples.keys() <= set(LOCAL), "timing key mismatch")
    result, components = [], []
    for mode in LOCAL:
        if mode not in cold:
            if mode != "NF_CUR" or mode in models:
                result.append(distribution_row(mode, "local_plan", "fixed_input", "pending_timing"))
            continue
        meta = cold[mode]
        check(meta["checkpoint_sha256"] == models[mode]["checkpoint_sha256"]
              and meta["sensor_sha256"] == models[mode]["sensor_sha256"]
              and meta["replay_sha256"] == REPLAY["short" if mode.endswith("_SHORT") else "long"]
              and meta["noise_sha256"] == noise_digest(TASK, 1201007, 52) and sha(meta["evidence_sha256"])
              and meta["device"] == "H200" and meta["batch"] == "1" and int(meta["warmup"]) >= 20
              and int(meta["n"]) >= 100 and int(meta["active_params"]) == PARAMS[parent(mode)]
              and meta["input_episode"] == "1201007" and meta["input_t"] == "52"
              and meta["policy_autocast"] == "0" and meta["matmul"] == "high", "timing protocol mismatch")
        attributes = {k: meta[k] for k in ("source", "device", "warmup", "input_episode", "input_t",
                                            "cold_start_ms", "first_plan_ms", "cohort", "replay_sha256",
                                            "sensor_sha256", "matmul", "policy_autocast")}
        by_phase = group_by(samples[mode], lambda r: r["phase"])
        check({"local_plan", "velocity20", "current", "sensors", "model"} <= by_phase.keys()
              and by_phase.keys() <= {"local_plan", *PHASES}
              and (parent(mode) == "V" or "touch" in by_phase)
              and (mode in CURRENT or "past" in by_phase), "incomplete phase timings")
        for phase, data in by_phase.items():
            check([int(v["i"]) for v in data] == list(range(int(meta["n"]))), "duplicated or missing samples")
            stats = distribution([r["wall_ms"] for r in data])
            if phase == "local_plan":
                attributes.update(stats, peak_allocated_mib=max(int(r["peak_allocated_bytes"]) for r in data)/2**20)
                continue
            attributes.update({phase+"_"+k: stats[k] for k in ("p50_ms", "p95_ms")})
            device = distribution([r["cuda_ms"] for r in data]) if all(r["cuda_ms"] for r in data) else {}
            components.append(dict(mode=mode, phase=phase, n=stats["n"], wall_p50_ms=stats["p50_ms"],
                                   wall_p95_ms=stats["p95_ms"], cuda_p50_ms=device.get("p50_ms"),
                                   cuda_p95_ms=device.get("p95_ms")))
        result.append(distribution_row(mode, "local_plan", "fixed_input", "verified", **attributes))
    return result, components


def online(source):
    episodes = unique((r for r in rows(source / "per_episode.csv") if r["stage"] != SCOPE), key)
    streams = group_by(rows(source / "clocks.csv.gz"), key)
    check(streams.keys() == episodes.keys(), "missing request times")
    for k, data in streams.items():
        n = int(episodes[k]["steps"])
        check([int(r["t"]) for r in data] == list(range(0, n, 4))
              and all(int(r["executed"]) == min(4, n-int(r["t"])) for r in data), "invalid request clock")
    for mode in MODES:
        data = [r for k, group in streams.items() if k[0] == mode for r in group]
        for queue in ("all", "T1", "T2"):
            selected = [r for r in data if queue == "all" or r["queue"] == queue]
            if selected:
                for clock, field in (("worker", "latency_ms"), ("online_roundtrip", "roundtrip_ms")):
                    stats = distribution([r[field] for r in selected])
                    yield distribution_row(mode, clock, queue, "verified", source="native_requests", **stats)


def tex(fixed):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Method & P50 (ms) & P95 (ms) & $>200$ ms & Peak (MiB) \\", r"\midrule"]
    for row in fixed:
        if row["status"] == "verified":
            lines.append(f"{NAMES[row['mode']]} & {row['p50_ms']:.2f} & {row['p95_ms']:.2f} & "
                         f"{row['over_deadline']}/{row['n']} & {row['peak_allocated_mib']:.1f} " + r"\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def build(source, timing, out, results=RESULTS):
    verify_sums(source)
    models = {r["mode"]: r for r in rows(source / "models.csv") if r["seed"] == "0"}
    fixed, components = fixed_rows(timing, models)
    data = fixed + list(online(source))
    by_clock = unique(data, lambda r: (r["mode"], r["clock"], r["group"]))
    for r in rows(results / PAPER / "timing/efficiency.csv"):
        if r["task"] == TASK and r["mode"] in OLD and r["status"] == "reused":
            trial = by_clock[r["mode"], r["clock"], r["group"]]
            if trial["source"] != "controller":
                check(all(abs(float(trial[k])-float(r[k])) < 1e-7 for k in
                          ("p50_ms", "p95_ms", "n", "over_deadline")), "old timing changed")
    write(out / "efficiency.csv", data)
    write(out / "efficiency_components.csv", components)
    (out / "efficiency.tex").write_text(tex(fixed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--index", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = new_output(args.out)
    extract(args.source, new_output(out / "inputs"), args.index)
    build(args.source, out / "inputs", out)
    seal(out)
