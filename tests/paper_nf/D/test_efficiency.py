"""Public frozen inputs only. No policy, CUDA or simulator is required."""
from pathlib import Path

import numpy as np
import pytest

from paper_nf.D.common import checked, hashes, keyed, table
from paper_nf.D.efficiency import ADAPTIVE, build
from paper_nf.D.receipts import clocks

RESULTS = Path(__file__).resolve().parents[3] / "docs/results"


def test_frozen_public_table(tmp_path):
    out = tmp_path / "timing"
    build(RESULTS, out)
    for manifest in ("READY", "SHA256SUMS"):
        for name, expected in hashes(out / manifest).items():
            checked(out / name, expected)
    rows = table(out / "efficiency.csv")
    check = keyed(rows, "clock", "group", "task", "mode")
    assert len(check) == 41
    assert sum(int(r["n"]) for r in rows if r["clock"] == "online_roundtrip") == 67792
    assert sum(int(r["n"]) for r in rows if r["origin"] != ADAPTIVE) == 1910
    pending = check["local_plan", "fixed_input", "recog07", "NF"]
    assert pending["status"] == "pending_user_timing_scope"
    assert pending["active_params"] == "24124170"
    assert not any(pending[k] for k in ("device", "n", "p95_ms", "train_seeds", "peak_allocated_mib"))
    nf = check["online_roundtrip", "T2", "recog07", "NF"]
    assert (nf["episodes"], nf["n"], nf["over_deadline"]) == ("45", "4627", "805")
    assert float(nf["p95_ms"]) == pytest.approx(216.76967656)
    assert float(nf["worker_p95_ms"]) == pytest.approx(145.19793261)
    assert sum(int(r["n"])-int(r["client_n"]) for r in rows if r["clock"] == "online_roundtrip") == 276
    steady = [r for r in rows if r["clock"] == "local_plan" and r["status"] == "reused"]
    assert len(steady) == 9
    for r in steady:
        assert (r["n"], r["batch"], r["warmup"]) == ("100", "1", "20")
        assert r["velocity20_p50_ms"] and not r["retrieval_ms"]
        assert bool(r["touch_p95_ms"]) == (r["mode"] != "V")
    uni = check["local_plan", "fixed_input", "univtac_grasp_classify", "NF"]
    assert float(uni["p95_ms"]) == pytest.approx(132.6755299)
    assert uni["over_deadline"] == "2"
    assert check["local_plan", "fixed_input", "recog07", "DPX"]["over_deadline"] == "1"
    assert check["vt_roundtrip", "8800-8804", "univtac_grasp_classify", "DP-Tactile"]["over_deadline"] == "24"
    assert check["legacy_roundtrip", "9000-9004", "recog07", "ACT-Tactile"]["device"] == "L20"
    with pytest.raises(FileExistsError):
        build(RESULTS, out)


def test_manifest_mismatch_and_duplicate(tmp_path):
    root = tmp_path / ADAPTIVE
    root.mkdir()
    (root / "SHA256SUMS").write_text("altered")
    with pytest.raises(ValueError, match="SHA-256"):
        build(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="duplicate"):
        keyed([dict(case="A")]*2, "case")


def test_missing_clocks_and_partial_prefix():
    rows = clocks([0, 4], np.array([4., 5.]), np.array([5., 6.]), None, None,
                  steps=5, stride=4, missing=True)
    assert len(rows) == 2 and all(r["pack_ms"] is r["client_ms"] is None for r in rows)


@pytest.mark.parametrize("field,values", [
    ("ticks", [0, 0]), ("worker", [1., np.nan]), ("worker", [0., 1.]),
    ("total", [2., 0.5]), ("pack", [2., 2.]), ("client", None), ("client", [1., -1.]),
])
def test_corrupt_request_clock(field, values):
    data = dict(ticks=np.arange(0, 8, 4), worker=np.ones(2), total=np.full(2, 2.),
                pack=np.ones(2), client=np.ones(2))
    data[field] = None if values is None else np.array(values)
    with pytest.raises(ValueError):
        clocks(**data, steps=8, stride=4, missing=False)
