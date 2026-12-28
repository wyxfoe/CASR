"""Recompute one timing cohort or summarize explicitly listed development rollouts.

CPU only. For example, pass --timing DIR_V DIR_D DIR_IS DIR_Full DIR_DPX.
Optionally pass --rollout EPISODE_DIR ... for a separate live latency report.
Writes JSON to stdout, never reads sensor pixels or connects to a worker.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_timing_core import CONTROL, budget_ms, distribution, summarize


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    require(h.hexdigest() == expected, f"checksum mismatch for {path.name}")
    return path


def read(path):
    return json.loads(path.read_text())


def reduce_series(data, series, local=False):
    require(len(series["warmup"]) == data["warmup"] and len(series["steady"]) == data["repeats"],
            "iteration count differs from protocol")
    rows = series["steady"]
    require(all(("cuda_ms" in r) != local for r in rows), "wrong clock scope")
    summary = summarize(rows, deadline=budget_ms(data["task"]) if local else None)
    if local:
        summary["worker_ms"] = distribution([r["worker_ms"] for r in rows])
    require(summary == series["summary"], "time or memory summary differs from raw samples")
    return summary


def cohort(folders):
    """Keep per-mode distributions separate and require identical clock/input conditions."""
    results = {}
    common = None
    for folder in folders:
        done = read(folder / "completed.json")
        data = read(verified(folder / "timing.json", done["timing_sha256"]))
        mode = data["mode"]
        require(mode not in results and data["batch"] == 1 and data["task"] in CONTROL,
                "duplicate mode or wrong task/batch")
        require(all(data[k] == done[k] for k in ("task", "mode", "seed", "steady_input",
                    "warmup", "repeats", "policy_parameters", "cold_start_ms"))
                and done["checkpoint_sha256"] == data["input_sha256"]["model.pt"],
                "receipt identity mismatch")
        initial = data["initial_plans"]
        require(len(initial) == 3 and initial[0]["length"] == 0 and data["steady_input"]["length"] > 0
                and all(initial[-1][k] == v for k, v in data["steady_input"].items()),
                "missing initial or history request")
        require(done["first_plan_ms"] == initial[0]["wall_ms"]
                and done["load_sensors_ms"] == data["load_sensors"]["wall_ms"]
                and done["load_policy_ms"] == data["load_policy"]["wall_ms"],
                "cold-start summary mismatch")
        require(len(data["flow_times"]) == 20 and np.allclose(data["flow_times"], np.arange(20) / 20,
                                                             atol=1e-7, rtol=0), "wrong sampler grid")
        signature = {k: data[k] for k in ("run_id", "revision", "source_sha256", "task", "seed",
                     "environment", "steady_input", "warmup", "repeats", "batch")}
        signature["cache_sha256"] = data["input_sha256"]["complete.json"]
        signature["stats_sha256"] = data.get("training", {}).get("stats_sha256")
        signature["replay_sha256"] = data["input_sha256"]["replay.npz"]
        signature["sensor_sha256"] = data["input_sha256"]["sensor.pt"]
        signature["noise_sha256"] = [r["noise_sha256"] for r in data["initial_plans"]]
        if common is None:
            common = signature
        else:
            require(common == signature, "mixed input, noise, device, code or timing protocol")
            require(common["environment"]["uuid_sha256"], "cannot verify same physical GPU")
        expected = {"current", "sensors", "model", "velocity20"}
        if mode != "V":
            expected.add("touch")
        if mode != "NH":
            expected.add("past")
        require(set(data["components"]) == expected, "missing or extra encoder timing")
        plan = reduce_series(data, data["local_plan"], local=True)
        stages = {k: reduce_series(data, series) for k, series in data["components"].items()}
        require(plan == done["local_plan"] and stages == done["components"], "receipt summary mismatch")
        results[mode] = dict(timing_sha256=done["timing_sha256"], checkpoint_sha256=done["checkpoint_sha256"],
                             cold_start_ms=data["cold_start_ms"], cuda_init_ms=data["cuda_init_ms"],
                             first_plan_ms=data["initial_plans"][0]["wall_ms"],
                             first_positive_length_ms=data["initial_plans"][1]["wall_ms"],
                             load_sensors_ms=data["load_sensors"]["wall_ms"],
                             load_policy_ms=data["load_policy"]["wall_ms"],
                             parameters=data["policy_parameters"], local_plan=plan, components=stages)
    return dict(protocol=common, by_mode=results)


def episode(folder, receipt):
    """Both round trips include packing. Only Uni records the inner client interval."""
    task = receipt["task"]
    if task == "recog07":
        path = verified(folder / "requests.json", receipt["sha256"]["requests.json"])
        rows = read(path)
        require(all(all(row[k] == receipt[k] for k in ("mode", "seed", "scene", "checkpoint_sha256"))
                    for row in rows), "request identity mismatch")
        names = dict(t="t", compute_ms="latency_ms", roundtrip_ms="roundtrip_ms")
        values = {k: np.asarray([row[v] for row in rows]) for k, v in names.items()}
    elif task == "univtac_grasp_classify":
        path = verified(folder / "trajectory.npz", receipt["hashes"]["trajectory.npz"])
        with np.load(path, allow_pickle=False) as trace:
            values = {k: trace[k] for k in ("t", "compute_ms", "client_ms", "pack_ms")}
            values["roundtrip_ms"] = trace["worker_ms"]
        require(np.allclose(values["roundtrip_ms"], values["pack_ms"] + values["client_ms"],
                            atol=1e-6, rtol=0), "inconsistent UniVTAC packing and client clocks")
    else:
        raise ValueError("unknown deployment task")
    ticks = np.arange(0, receipt["steps"], CONTROL[task][0])
    require(len(ticks) > 0 and np.array_equal(values.pop("t"), ticks)
            and all(x.shape == ticks.shape for x in values.values()), "missing request or wrong cadence")
    return values


def live(folders):
    """Summarize observed request durations without inferring queue or wire time."""
    groups, seen = defaultdict(list), set()
    for folder in folders:
        receipt = read(folder / "completed.json")
        task, mode, seed = (receipt[k] for k in ("task", "mode", "seed"))
        key = task, mode, seed, receipt["scene"]
        require(key not in seen, "duplicate deployment episode")
        seen.add(key)
        group = (task, mode, seed, receipt["checkpoint_sha256"], receipt["revision"])
        groups[group].append(episode(folder, receipt))
    result = []
    for (task, mode, seed, checkpoint, revision), entries in groups.items():
        times = {k: distribution(np.concatenate([e[k] for e in entries]),
                                 budget_ms(task) if k == "roundtrip_ms" else None)
                 for k in entries[0]}
        result.append(dict(task=task, mode=mode, seed=seed, checkpoint_sha256=checkpoint,
                           revision=revision, episodes=len(entries), **times))
    return dict(scope="request weighted, includes first requests, roundtrip includes packing",
                queue_ms=None, serialization_ms=None, topology="not inferred", groups=result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", nargs="+", type=Path)
    parser.add_argument("--rollout", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if not (args.timing or args.rollout):
        parser.error("provide at least one timing or rollout directory")
    report = {}
    if args.timing:
        report["isolated"] = cohort(args.timing)
    if args.rollout:
        report["deployed"] = live(args.rollout)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
