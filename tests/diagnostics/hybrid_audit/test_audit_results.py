"""Synthetic algebra and index tests for the CPU-only Hybrid audit reducers."""
import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts" / "diagnostics" / "hybrid_audit"


@pytest.fixture
def reducer(monkeypatch):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name+".py"))
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        return mod
    load("archive")
    return load


def test_strata_are_paired_and_never_duplicate(reducer):
    stratify = reducer("prepare").stratify
    ids = np.array([[episode, t] for episode in (9, 4, 5) for t in range(30)])
    phase = np.array(["approach", "transfer", "released"] * 30)
    expected = stratify(ids, phase, 9, "draw/val/v1")
    np.testing.assert_array_equal(expected, stratify(ids, phase, 9, "draw/val/v1"))
    assert len(set(zip(ids[expected, 0], phase[expected]))) == 9
    np.testing.assert_array_equal(stratify(ids, phase, 192, "x"), np.arange(90))


def test_force_phases_are_pre_action_and_episode_local(reducer, tmp_path):
    classify = reducer("prepare").tactile_groups
    path = tmp_path / "events.csv"
    with path.open("w") as stream:
        w = csv.writer(stream)
        w.writerow(["episode", "split", "pre_action", "frame", "left_gel_N", "right_gel_N"])
        for ep, forces in enumerate([(0, 1, 0, 1, 0), (0, 0, 0)]):
            for t, value in enumerate(forces):
                w.writerow([f"recog/07/{ep}", "val", 1, t, value if t == 1 else 0, value if t == 3 else 0])
    groups = classify(path)
    assert list(groups["recog/07/0"]) == ["before", "contact", "between", "contact", "after"]
    assert set(groups["recog/07/1"]) == {"no_contact"}


def test_balanced_trajectory_weights_and_curve_interval(reducer):
    a = reducer("audit_results")
    x = np.array([1., 1., 1., 9.])[None, None, :]
    groups = a.group_by(np.array([5, 5, 5, 6]))
    row = {}
    a.describe(row, "value", x, groups, typical=True)
    assert row == {"value": 5., "value_lo": 1., "value_hi": 9.}
    assert row["value"] != np.mean(x)
    assert np.isnan(a.interval([1.])).all()


def test_negative_dot_and_opposed_sum_are_distinct(reducer):
    a = reducer("audit_results")
    # The direct vector has a large orthogonal part in all cases.
    q = np.array([[1., 0.], [1., 0.], [0., 0.]])
    d = np.array([[-.1, 5.], [-2., 5.], [3., 4.]])
    qn, dn, both = [np.linalg.norm(v, axis=1) for v in (q, d, q+d)]
    g = dict(p_total_query_l2=qn, p_total_direct_l2=dn, p_total_sum_l2=both,
             p_total_dot=np.sum(q*d, axis=1), p_total_cancel=1-both/(qn+dn),
             p_jg_sum_cos=np.zeros(3))
    r = a.gradient_metrics(g)
    np.testing.assert_equal(r["negative"], [1., 1., np.nan])
    np.testing.assert_equal(r["against_q"], [0., 1., np.nan])
    np.testing.assert_equal(r["against_d"], [0., 0., np.nan])
    assert np.isnan(r["cos"][-1])


def test_pullback_uses_native_gate_without_rewriting_model(reducer):
    a = reducer("audit_results")
    g = dict(tac_gate=np.array([.8, -.4]), t_total_query_l2=np.array([1., 1.5]),
             t_total_direct_l2=np.array([4., 1.2]))
    r = a.tactile_pullback(g)
    np.testing.assert_allclose(r["direct_gain"], [.8, .4])
    np.testing.assert_allclose(r["query_gain"], [.2, .5])
    g["tac_gate"][0] = 0
    with pytest.raises(ValueError, match="zero direct gate"):
        a.tactile_pullback(g)


def test_crossed_seed_and_episode_resampling_preserves_pairs(reducer):
    paired = reducer("crosscheck").paired
    eps = np.array([8, 8, 9, 11, 11, 11])
    arr = np.arange(1, 19).reshape((3, 6))
    result = paired(arr, arr+5, eps)
    np.testing.assert_allclose([result[k] for k in ("lo", "hi", "mse_gap")], -5)
    assert result["seeds_lower"] == result["trajectories_lower"] == 3
    assert result["rmse_gap"] == np.sqrt(arr.mean())-np.sqrt(arr.mean()+5)
    null = paired(arr, arr, eps)
    assert null["rmse_lo"] == null["rmse_hi"] == 0


def test_result_exports_are_create_only(reducer, tmp_path):
    a = reducer("archive")
    f = tmp_path / "run.json"
    a.save(f, {"complete": True})
    with pytest.raises(FileExistsError):
        a.save(f, {"complete": False})
    assert a.load(f) == {"complete": True}
