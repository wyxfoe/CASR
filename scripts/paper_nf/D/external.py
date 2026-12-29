"""Historical ACT/DP timing. Keep native samplers, devices and clocks separate."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from adaptive_audit.core import TM, UNI, check, matches, parse
from adaptive_audit.latency import distribution

from .common import checked, keyed, table
from .receipts import compare, external_clocks

VT = "vt_baselines_20261228_173154"
DEV = "casr_development"
SOURCES = {
    f"{VT}/uni_packets.csv": "84de9e672d03a0c75d2db471beb867bcd822571d8778d3fb3da47b708fb2c08c",
    f"{VT}/uni_scenes.csv": "bd5ec747b1ce6849d7910738cc32b2dab688556858da8c8c2e0c3421c9a0d509",
    f"{VT}/uni_training.csv": "209af54cf536de56e7401ebe4dfa3d7734436073d2f294e0d35ef3869a83afa8",
    f"{DEV}/deployment_efficiency.csv": "d3019072015b355b86d2ce6e564c026ae0f7fbdbdb53725052aa86e1434d2708",
    f"{DEV}/nominal_sources.csv": "8b9e46c7aa11607ff88629668422fdf5b5a7514a5930f31a6e647ec0c8c0342f",
}
NAMES = {"act_tactile": "ACT-Tactile", "act": "ACT-RGB", "diffusion": "DP-RGB"}


def legacy(row, task):
    return dict(task=task, group="9000-9004" if task == TM else "8800-8804",
                mode=NAMES[row["policy"]], origin=DEV, clock="legacy_roundtrip", status="reused",
                train_seeds="0", device="L20" if row["device"] == "L20" else "L20 + H200",
                episodes=5, manifest_params=row["recorded_parameters"], n=row["replans"],
                p50_ms=row["roundtrip_p50_ms"], p95_ms=row["roundtrip_p95_ms"],
                maximum_ms=row["roundtrip_max_ms"], deadline_ms=row["replan_window_ms"],
                over_deadline=row["roundtrips_over_window"], source="deployment_efficiency.csv")


def validate_legacy(row, samples):
    stats = distribution(samples, float(row["deadline_ms"]))
    compare(row, dict(n=stats["n"], p50_ms=stats["p50"], p95_ms=stats["p95"],
                      maximum_ms=stats["maximum"], over_deadline=stats["over_deadline"]))


def baselines(results, runs):
    for name, expected in SOURCES.items():
        checked(results / name, expected)
    old = keyed(table(results / DEV / "deployment_efficiency.csv"), "task", "policy")
    sources = keyed(table(results / DEV / "nominal_sources.csv"), "task", "policy")
    for policy in NAMES:
        key = "recog/07", policy
        row = legacy(old[key], TM)
        source = sources[key]
        check(source["checkpoint"] == old[key]["checkpoint"], "legacy Recog weights")
        if runs is not None:
            path = runs / Path(source["receipt"]).relative_to("runs")
            log = parse(checked(path, source["sha256"]).read_bytes())
            matches(log, dict(train_seed=0, seeds=list(range(9000, 9005)),
                              checkpoint_sha256=source["checkpoint"]), "legacy Recog keys")
            samples = parse(path.with_name("worker_ms.json").read_bytes())
            check(len(samples) == sum((e["steps"]+3)//4 for e in log["episodes"]), "Recog calls")
            validate_legacy(row, samples)
        yield row

    packets = keyed(table(results / VT / "uni_packets.csv"), "case", "step")
    models = keyed(table(results / VT / "uni_training.csv"), "method")
    scenes = keyed(table(results / VT / "uni_scenes.csv"), "method", "scene")
    for method in ("ACT-RGB", "DP-RGB", "ACT-Tactile", "DP-Tactile"):
        model = models[method,]
        tactile = model["cohort"] == "VT"
        rtt, block = [], []
        for scene in range(8800, 8805):
            trial = scenes[method, str(scene)]
            check(model["seed"] == "0" and model["weights_sha256"] == trial["weights_sha256"],
                  "legacy UniVTAC weights")
            ticks = range(0, int(trial["steps"]), 8)
            if tactile:
                sample = [packets.pop((f"{scene}_{trial['policy']}", str(t))) for t in ticks]
                rtt.extend(float(x["rtt_ms"]) for x in sample)
                block.extend(float(x["compute_ms"]) for x in sample)
            if runs is not None:
                times, compute = external_clocks(runs, trial)
                check(len(times) == len(ticks), "UniVTAC calls")
                if tactile:
                    np.testing.assert_array_equal(times, rtt[-len(ticks):])
                    np.testing.assert_array_equal(compute, block[-len(ticks):])
                else:
                    rtt.extend(times)
        if not tactile:
            # This is the same RGB cohort cited by the VT release. Count once.
            record = old["grasp_classify", model["policy"]]
            check(record["checkpoint"] == model["weights_sha256"], "RGB cohort mismatch")
            row = legacy(record, UNI)
            if runs is not None:
                validate_legacy(row, rtt)
            yield row
            continue
        stats = distribution(rtt, 8000/60)
        compute = distribution(block)
        yield dict(task=UNI, group="8800-8804", mode=method, origin=VT, clock="vt_roundtrip",
                   status="reused", train_seeds="0", device="L20 + H200", episodes=5,
                   manifest_params=model["params"], n=stats["n"], p50_ms=stats["p50"],
                   p95_ms=stats["p95"], maximum_ms=stats["maximum"], deadline_ms=stats["deadline_ms"],
                   over_deadline=stats["over_deadline"], block_p50_ms=compute["p50"],
                   block_p95_ms=compute["p95"], source="uni_packets.csv")
    check(not packets, "unmatched VT requests")
