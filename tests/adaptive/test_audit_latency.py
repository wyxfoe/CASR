import json

import pytest

from adaptive_audit.core import TM, sha
from adaptive_audit.latency import online, timings
from adaptive_audit.rollouts import noise_digest

PIN = "9"*64


def test_online_respects_short_episodes_and_missing_phases():
    raw = [dict(queue="T1", mode="D", seed=0, scene=s, execution_ms=200., compute_ms=90., roundtrip_ms=r,
                pack_ms=1. if s == 9001 else None, client_ms=r-1 if s == 9001 else None)
           for s, r in ((9000, 201), (9001, 110), (9001, 120))]
    rows = {r["clock"]: r for r in online(raw) if r["seed"] == "all"}
    assert rows["roundtrip_ms"]["p50"] == 120
    assert rows["roundtrip_ms"]["over_deadline"] == 1
    assert rows["client_ms"]["missing"] == 1 and rows["client_ms"]["n"] == 2


def test_separate_cold_steady_and_synchronized_phases(tmp_path):
    folder = tmp_path/"timing"/"Full_s0"
    folder.mkdir(parents=True)
    key = dict(task=TM, mode="Full", seed=0)
    training = dict(git="rev", config_hash=PIN, params=10, trainable=10, stats_sha256={"X": PIN})
    model = dict(**training, checkpoint_sha256=PIN, cache_sha256=PIN, sensor_sha256=PIN, receipt_sha256=PIN)
    models = {(TM, "Full", 0): model}
    inputs = dict.fromkeys(("model.pt", "sensor.pt", "replay.npz", "complete.json", "completed.json"), PIN)
    initial = [dict(episode=1201007, t=t, length=min(t, 31), wall_ms=410.,
                    noise_sha256=noise_digest(TM, 1201007, t)) for t in (0, 4, 52)]
    common = dict(**key, steady_input=dict(episode=1201007, t=52, length=31), warmup=1, repeats=2,
                  cold_start_ms=2100., policy_parameters=dict(total=10, trainable=10))
    env = dict(matmul="high", policy_autocast=False, uuid_sha256=PIN, device="H200")
    phases = {}
    for name in ("local_plan", "sensors", "current", "past", "touch", "model", "velocity20"):
        local = name == "local_plan"
        clock = "worker_ms" if local else "cuda_ms"
        row = dict(allocated_bytes=1, reserved_bytes=2, peak_allocated_bytes=3, peak_reserved_bytes=6)
        dist = dict(n=2, p50=200., p95=209., maximum=210., mean=200.)
        summary = dict(wall_ms=dict(dist, deadline_ms=200., over_deadline=1) if local else dist,
                       peak_allocated_bytes=3, peak_reserved_bytes=6, max_increase_allocated_bytes=2,
                       max_increase_reserved_bytes=4, **{clock: dist})
        records = [dict(**row, wall_ms=x, **{clock: x}) for x in (900., 190., 210.)]
        phases[name] = dict(warmup=records[:1], steady=records[1:], summary=summary)
    plan = phases.pop("local_plan")
    doc = dict(**common, run_id=tmp_path.name, revision="rev", environment=env, source_sha256={"x": PIN},
               batch=1, training=training, input_sha256=inputs, initial_plans=initial, cuda_init_ms=10.,
               load_sensors=dict(wall_ms=50.), load_policy=dict(wall_ms=70.), flow_times=[i/20 for i in range(20)],
               local_plan=plan, components=phases)
    (folder/"timing.json").write_text(json.dumps(doc))
    done = dict(**common, timing_sha256=sha(folder/"timing.json"), checkpoint_sha256=PIN, first_plan_ms=410.,
                load_sensors_ms=50., load_policy_ms=70., local_plan=plan["summary"],
                components={k: v["summary"] for k, v in phases.items()})
    (folder/"completed.json").write_text(json.dumps(done))
    result = timings(tmp_path, [folder], models, (ValueError,))
    assert not result["timing_issues"]
    assert result["timing_cold"][0]["first_plan_ms"] == 410
    assert result["timing_steady"][0]["p95"] == 209 and not result["timing_steady"][0]["recommended_counts"]
    assert len(result["timing_steady"]) == 7
    done["local_plan"]["wall_ms"]["p50"] = 190.
    (folder/"completed.json").write_text(json.dumps(done))
    assert "p50" in timings(tmp_path, [folder], models, (ValueError,))["timing_issues"][0]["issue"]
