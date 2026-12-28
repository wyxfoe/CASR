"""Recompute request-weighted times. Online requests and E's synchronized replay stay separate."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .core import TM, UNI, check, digest, is_hash, local, matches, parse, sha
from .rollouts import noise_digest


def distribution(values, window=None):
    x = np.asarray(values, float)
    check(x.ndim == 1 and x.size and np.isfinite(x).all() and x.min() >= 0, "invalid durations")
    p50, p95 = np.quantile(x, [.5, .95])
    result = dict(n=len(x), p50=p50, p95=p95, maximum=x.max(), mean=x.mean())
    if window:
        result.update(deadline_ms=window, over_deadline=int((x > window).sum()))
    return result


def online(rows):
    groups = defaultdict(list)
    for r in rows:
        for seed in (r["seed"], "all"):
            groups[r["queue"], r["mode"], seed].append(r)
    out = []
    for (queue, mode, seed), data in groups.items():
        for field in ("compute_ms", "roundtrip_ms", "pack_ms", "client_ms"):
            values = [r[field] for r in data if r[field] is not None]
            if values:
                window = data[0]["execution_ms"] if field in ("compute_ms", "roundtrip_ms") else None
                out.append(dict(queue=queue, mode=mode, seed=seed, clock=field,
                                episodes=len({(r["scene"], r["seed"]) for r in data}),
                                requests=len(data), missing=len(data)-len(values), **distribution(values, window)))
    return out


def reduce_phase(raw, done, warmup, repeats, window=None):
    check(len(raw["warmup"]) == warmup and len(raw["steady"]) == repeats, "iteration count")
    rows = raw["steady"]
    all_rows = raw["warmup"]+rows
    clock = "worker_ms" if window else "cuda_ms"
    check(all(("cuda_ms" not in r) == bool(window) and min(r["wall_ms"], r[clock]) >= 0
              for r in all_rows), "wrong clock")
    result = dict(wall_ms=distribution([r["wall_ms"] for r in rows], window))
    result[clock] = distribution([r[clock] for r in rows])
    for name in ("allocated_bytes", "reserved_bytes"):
        check(all(r["peak_"+name] >= r[name] >= 0 for r in all_rows), "memory high-water mark")
        result["peak_"+name] = max(r["peak_"+name] for r in rows)
        result["max_increase_"+name] = max(r["peak_"+name]-r[name] for r in rows)
    for ref in (raw["summary"], done):
        for field, stats in result.items():
            if isinstance(stats, dict):
                matches(ref[field], stats, "steady "+field)
            else:
                matches(ref, {field: stats}, "memory")
    return {**result["wall_ms"], **{clock+"_"+k: v for k, v in result[clock].items()},
            **{k: v for k, v in result.items() if not isinstance(v, dict)}}


def verify_timing(run, folder, models):
    folder = local(folder.absolute())
    check(folder.is_relative_to(run), "timing input must be in the run")
    done = parse(local(folder/"completed.json").read_bytes())
    file = local(folder/"timing.json")
    check(sha(file) == done["timing_sha256"], "timing digest")
    data = parse(file.read_bytes())
    task, mode, seed = (data[k] for k in ("task", "mode", "seed"))
    check(task in (TM, UNI) and (task, mode, seed) in models, "unlinked timing parent")
    model = models[task, mode, seed]
    matches(data, dict(run_id=run.name, batch=1), "timing identity")
    matches(data["training"], {k: model[k] for k in ("git", "config_hash", "params", "trainable",
                                                      "stats_sha256")}, "timing checkpoint")
    matches(data["policy_parameters"], dict(total=model["params"], trainable=model["trainable"]),
            "parameter count")
    hashes = data["input_sha256"]
    matches(hashes, {"model.pt": model["checkpoint_sha256"], "sensor.pt": model["sensor_sha256"],
                     "complete.json": model["cache_sha256"], "completed.json": model["receipt_sha256"]},
            "timing input")
    env = data["environment"]
    matches(env, dict(matmul="high", policy_autocast=False), "timing precision")
    check(is_hash(env["uuid_sha256"]) and is_hash(hashes["replay.npz"]), "unverified device or replay")
    episode, ticks = (1201007, [0, 4, 52]) if task == TM else (83, [0, 8, 16])
    check(len(data["initial_plans"]) == 3 and len(data["flow_times"]) == 20 and
          np.allclose(data["flow_times"], np.arange(20)/20, atol=1e-7, rtol=0), "flow timing grid")
    for t, r in zip(ticks, data["initial_plans"]):
        matches(r, dict(episode=episode, t=t, length=min(t, 31), noise_sha256=noise_digest(task, episode, t)),
                "initial timing request")
    matches(data["steady_input"], dict(episode=episode, t=ticks[-1], length=min(31, ticks[-1])), "steady input")
    warmup, repeats = data["warmup"], data["repeats"]
    check(warmup >= 0 and repeats > 0, "timing counts")
    keys = ("task", "mode", "seed", "steady_input", "warmup", "repeats", "policy_parameters", "cold_start_ms")
    matches(done, dict(**{k: data[k] for k in keys}, checkpoint_sha256=model["checkpoint_sha256"],
                       first_plan_ms=data["initial_plans"][0]["wall_ms"],
                       load_sensors_ms=data["load_sensors"]["wall_ms"],
                       load_policy_ms=data["load_policy"]["wall_ms"]), "timing receipt")
    signature = digest([{k: data[k] for k in ("task", "seed", "revision", "environment", "source_sha256",
                                               "steady_input", "warmup", "repeats")}, hashes["replay.npz"]])
    components = {"current", "sensors", "model", "velocity20"}
    if mode != "NH":
        components.add("past")
    if mode != "V":
        components.add("touch")
    check(data["components"].keys() == done["components"].keys() == components, "encoder coverage")
    label = dict(task=task, mode=mode, seed=seed, cohort=signature, device=env["device"], params=model["params"],
                 warmup=warmup, repeats=repeats, recommended_counts=warmup >= 20 and repeats >= 100)
    cold = dict(**label, timing_sha256=done["timing_sha256"], cuda_init_ms=data["cuda_init_ms"],
                **{k: done[k] for k in ("cold_start_ms", "load_sensors_ms", "load_policy_ms", "first_plan_ms")})
    rows = []
    for phase in ["local_plan", *sorted(components)]:
        if phase == "local_plan":
            raw, ref = data[phase], done[phase]
            window = 200. if task == TM else 8000/60
        else:
            raw, ref = data["components"][phase], done["components"][phase]
            window = None
        rows.append(dict(**label, phase=phase, **reduce_phase(raw, ref, warmup, repeats, window)))
    return cold, rows


def timings(run, folders, models, errors):
    cold, steady, issues = [], [], []
    seen = set()
    for i, folder in enumerate(folders):
        try:
            head, details = verify_timing(run, folder, models)
            key = head["cohort"], head["mode"]
            check(key not in seen, "duplicate timing cohort member")
            seen.add(key)
            cold.append(head)
            steady.extend(details)
        except errors as exc:
            issues.append(dict(input_index=i, status="missing" if isinstance(exc, FileNotFoundError) else "invalid",
                               issue=type(exc).__name__+" "+str(exc)[:160]))
    return dict(timing_cold=cold, timing_steady=steady, timing_issues=issues)
