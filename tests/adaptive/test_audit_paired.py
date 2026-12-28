import json
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_audit.core import Evidence, parse
from adaptive_audit.paired import comparisons, interval, reset_delta, summarize


def record(mode, scene, seed, outcome, *, offset=0., sign=1):
    return dict(mode=mode, queue="T2", scene=scene, seed=seed, success=outcome, _noise=["abc"],
                _poses=dict(initial_joints=[offset]+[0.]*8, initial_goal=[0., 0., 0., sign, 0., 0., 0.]))


def test_pair_order_and_partial_cluster_weighting():
    rows = []
    for seed in range(3):
        rows += [record("Full", 9100, seed, True), record("DPX", 9100, seed, False, sign=-1)]
    rows += [record("Full", 9101, 1, False), record("DPX", 9101, 1, True, offset=1e-9),
             record("DPX", 9102, 1, True), record("Full", 9102, 2, False)]
    out = comparisons(rows[::-1], SimpleNamespace(scenes={}))
    all_pairs, strict = [p for p in out["paired"] if p["primary"] and p["seed"] == "all"]
    assert (all_pairs["pairs"], all_pairs["clusters"], all_pairs["wins"], all_pairs["losses"]) == (4, 2, 3, 1)
    assert all_pairs["delta_pp"] == 0 and all_pairs["pooled_delta_pp"] == 50
    assert all_pairs["cluster_wins"] == all_pairs["cluster_losses"] == 1
    assert all_pairs["seed_deltas_pp"] == [100, 0, 100]
    assert all_pairs["seed_range_pp"] == 100
    assert (all_pairs["ci95_low_pp"], all_pairs["ci95_high_pp"]) == (-100., 100.)
    assert strict["delta_pp"] == 100 and strict["ci95_high_pp"] is None
    assert strict["excluded_reset"] == 1 and strict["unmatched_or_ineligible"] == 41
    with pytest.raises(ValueError, match="duplicate"):
        comparisons(rows+rows[:1], SimpleNamespace(scenes={}))


def test_interaction_needs_complete_same_seed_quartet():
    rows = [record(m, 9100, 0, m in ("Full", "SS")) for m in ("Full", "IS", "SD", "SS")]
    rows += [record(m, 9101, 0, False) for m in ("Full", "IS", "SD")]
    out = comparisons(rows, SimpleNamespace(scenes={}))
    matched = [r for r in out["paired_keys"] if r["contrast"].startswith("(")]
    assert len(matched) == 1 and matched[0]["diff"] == 2
    cluster = next(r for r in out["paired_scenes"] if r["contrast"].startswith("("))
    assert cluster["wins"] == 1 and cluster["delta_pp"] == 200


def test_reset_sign_and_empty_groups():
    a = {"joints": np.arange(9), "objects": [[0, 1, 0, 1, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0]]}
    b = dict(a, objects=[[0, 1, 0, -1, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0]])
    assert not any(reset_delta(a, b).values())
    assert interval([]) == (None, None)
    assert all(row["success_rate"] is None for row in summarize([]))


def test_duplicate_nonfinite_and_damaged_bytes(tmp_path):
    with pytest.raises(ValueError):
        parse('{"a":1,"a":2}')
    with pytest.raises(ValueError):
        parse('{"a":1e999}')
    (tmp_path/"completed.json").write_text(json.dumps({"hashes": {"test.json": "0"*64}}))
    (tmp_path/"test.json").write_text("{}")
    ev = Evidence(tmp_path)
    ev.seal("hashes")
    with pytest.raises(ValueError, match="checksum"):
        ev.json("test.json")
