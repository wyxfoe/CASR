"""Read-only aggregation of synthetic, sealed timing and rollout records."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import adaptive_timing_report as report


def save(path, obj):
    path.write_text(json.dumps(obj))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode(tmp_path, uni, scene, rtt, stride=None):
    root = tmp_path / str(scene)
    root.mkdir()
    task = "univtac_grasp_classify" if uni else "recog07"
    step = 8 if uni else 4
    done = dict(task=task, mode="Full", seed=0, scene=scene, revision="b" * 40,
                steps=len(rtt) * step, checkpoint_sha256="c" * 64)
    ticks = [i * (stride or step) for i in range(len(rtt))]
    if uni:
        path = root / "trajectory.npz"
        np.savez(path, t=ticks, worker_ms=rtt, pack_ms=np.ones(len(rtt)),
                 client_ms=np.array(rtt) - 1, compute_ms=np.full(len(rtt), 20.0))
        done["hashes"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    else:
        values = [dict(done, latency_ms=20.0, roundtrip_ms=v, t=t) for t, v in zip(ticks, rtt)]
        done["sha256"] = {"requests.json": save(root / "requests.json", values)}
    save(root / "completed.json", done)
    return root


def test_different_client_clocks_are_mapped_to_the_right_scope(tmp_path, capsys):
    # Synthetic IDs only. No archived episode data is used.
    first = episode(tmp_path, False, 1, [1000, 200, 201])
    second = episode(tmp_path, False, 2, [21])
    third = episode(tmp_path, True, 3, [133.33, 134])
    report.main(["--rollout", str(first), str(second), str(third)])
    data = json.loads(capsys.readouterr().out)["deployed"]
    assert data["queue_ms"] is data["serialization_ms"] is None
    tac, uni = data["groups"]
    assert tac["episodes"] == 2
    assert tac["roundtrip_ms"]["n"] == 4
    assert tac["roundtrip_ms"]["p50"] == 200.5
    assert tac["roundtrip_ms"]["over_deadline"] == 2
    assert uni["roundtrip_ms"]["over_deadline"] == 1
    assert uni["compute_ms"]["p50"] == tac["compute_ms"]["p50"] == 20
    assert uni["pack_ms"]["p95"] == 1
    assert uni["client_ms"]["p50"] == pytest.approx(132.665)


@pytest.mark.parametrize("uni", [False, True])
def test_rollout_rejects_duplicate_stale_and_incomplete_records(tmp_path, uni):
    first = episode(tmp_path, uni, 1, [100, 130])
    with pytest.raises(ValueError, match="duplicate"):
        report.live([first, first])
    invalid = episode(tmp_path, uni, 2, [100, 130], stride=3)
    with pytest.raises(ValueError, match="cadence"):
        report.live([invalid])
    path = first / ("trajectory.npz" if uni else "requests.json")
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        report.live([first])


def test_summary_must_reproduce_raw_samples():
    row = dict(allocated_bytes=5, peak_allocated_bytes=10, reserved_bytes=20,
               peak_reserved_bytes=35, wall_ms=128., cuda_ms=120.)
    series = dict(warmup=[dict(row, wall_ms=1000.)], steady=[row], summary=report.summarize([row]))
    config = dict(warmup=1, repeats=1)
    assert report.reduce_series(config, series)["wall_ms"]["p95"] == 128
    series["steady"][0]["wall_ms"] = 130
    with pytest.raises(ValueError, match="summary differs"):
        report.reduce_series(config, series)
