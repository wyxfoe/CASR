"""Regression checks on the actual frozen Recog 07 ledgers. No simulated trials."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.casr_direct_temporal.statistics.__main__ import build
from scripts.casr_direct_temporal.statistics.audit import historical_hardware
from scripts.casr_direct_temporal.statistics.estimates import estimate, ratio, sampling_plan
from scripts.casr_direct_temporal.statistics.paired import contrasts, keys, paired
from scripts.casr_direct_temporal.statistics.records import (
    HISTORICAL, METRICS, MODES, SCENES, SEEDS, indexed, load_records, read, sha256, write,
)
from scripts.casr_direct_temporal.statistics.summaries import summarize


ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / "docs" / "results" / "st44_45_20261230_022604"
EPISODES = FROZEN / "per_episode.csv"
MODELS = FROZEN / "models.csv"


@pytest.fixture(scope="module")
def ledger():
    return load_records(EPISODES, HISTORICAL, MODELS)


@pytest.fixture(scope="module")
def reports(ledger):
    return paired(ledger, HISTORICAL, {})


def test_ledger_rejects_duplicates_and_incomplete_matrix(ledger):
    assert len(ledger) == len(HISTORICAL)*len(SCENES)*len(SEEDS)
    with pytest.raises(ValueError, match="duplicate"):
        indexed([*ledger.values(), next(iter(ledger.values()))], HISTORICAL)
    with pytest.raises(ValueError, match="Missing"):
        indexed(ledger.values(), MODES)


def test_all_archived_stage_denominators_and_values(ledger):
    ref = {(r["mode"], r["seed"], r["metric"]): r for r in read(FROZEN / "stage_metrics.csv")}
    for row in summarize(ledger, HISTORICAL)["stage_metrics"]:
        prior = ref[row["mode"], str(row["seed"]), row["metric"]]
        assert prior["unit"] == row["unit"] and prior["basis"] == row["basis"]
        for field in ("num", "den", "pct", "median", "unknown", "ineligible"):
            if row[field] is None:
                assert prior[field] == ""
            else:
                assert row[field] == pytest.approx(float(prior[field]), abs=1e-10)


def test_original_paired_intervals_and_reversed_signs(reports):
    known = {(r["arms"], r["metric"], r["seed"], r["subset"]): r
             for r in read(FROZEN / "paired_effects.csv") if r["kind"] == "direct"}
    hits = set()
    for r in reports["paired_effects"]:
        m = r["arms"]
        direct = (m, r["metric"], str(r["seed"]), r["subset"])
        reverse = ("|".join(m.split("|")[::-1]), *direct[1:])
        if direct not in known and reverse not in known:
            continue
        forward = direct in known
        prev = known[direct if forward else reverse]
        hits.add(m)
        assert r["pairs"] == int(prev["pairs"]) and r["strict_pairs"] == int(prev["strict_pairs"])
        if not r["pairs"]:
            assert all(r[k] is None for k in ["wins", "ties", "losses", "delta_pp", "ci95_low_pp", "ci95_high_pp"])
            assert r["status"] == "unavailable"
            continue
        for name, rev in [("wins", "losses"), ("losses", "wins"), ("ties", "ties")]:
            assert r[name] == int(prev[name if forward else rev])
        for name, rev in [("delta_pp", "delta_pp"), ("ci95_low_pp", "ci95_high_pp"), ("ci95_high_pp", "ci95_low_pp")]:
            signed = float(prev[name]) if forward else -float(prev[rev])
            assert r[name] == pytest.approx(signed, abs=1e-9)
    assert hits == {
        "|".join(p) for p in contrasts(HISTORICAL).values() if p != ("NF_SPAVG", "D_SPAVG")}


def test_original_four_arm_interaction_from_same_draws(ledger):
    indices, _ = sampling_plan()
    prior = [r for r in read(FROZEN / "paired_effects.csv") if
             r["kind"] == "interaction" and r["seed"] == r["subset"] == "all"]
    assert prior
    for row in prior:
        arms = row["arms"].split("|")
        matches, _ = keys(ledger, {}, row["contrast"], arms)
        values = {(r["scene"], r["seed"]): r["delta_"+row["metric"]] for r in matches}
        summary = estimate(values)
        x = np.array([[int(ledger[m, s, c][row["metric"]]) for m in arms] for c in SCENES for s in SEEDS])
        direct = (x @ np.array([1, -1, -1, 1])).reshape(len(SCENES), -1)
        distribution = direct[indices].mean(axis=(1, 2))*100
        assert summary["estimate"] == pytest.approx(float(row["delta_pp"]))
        assert [summary["ci95_low"], summary["ci95_high"]] == pytest.approx(
            np.percentile(distribution, [2.5, 97.5]), abs=1e-9)
        for bound in ("ci95_low", "ci95_high"):
            assert summary[bound] == pytest.approx(float(row[bound+"_pp"]), abs=1e-9)


def test_shared_cluster_draws_and_empty_strata(ledger):
    indices, weights = sampling_plan()
    rng = np.random.default_rng(20261229)
    assert np.array_equal(indices, rng.integers(0, 20, size=(10_000, 20)))
    assert np.array_equal(weights, np.array([np.bincount(r, minlength=20) for r in indices]))
    assert not indices.flags.writeable and not weights.flags.writeable
    assert estimate({})["estimate"] is None and estimate({})["valid_draws"] == 0
    assert estimate({(c, s): int(ledger["V", s, c]["success"]) for c in SCENES[:1] for s in SEEDS})["ci95_low"] is None
    no_lift = [r for r in ledger.values() if r["correct_lift"] == "0"]
    nums = [sum(int(r["success"]) for r in no_lift if int(r["scene"]) == c) for c in SCENES]
    dens = [sum(int(r["correct_lift"]) for r in no_lift if int(r["scene"]) == c) for c in SCENES]
    assert ratio(nums, dens)["estimate"] is None


def test_marginal_rates_and_descriptive_lift_decomposition(ledger, reports):
    summary = summarize(ledger, HISTORICAL)
    for row in summary["absolute_results"]:
        trials = [r for (m, _, _), r in ledger.items() if m == row["mode"]]
        lifted = [r for r in trials if int(r["correct_lift"])]
        assert row["placement_den"] == len(lifted)
        assert row["placement_num"] == sum(int(r["success"]) for r in lifted)
    for r in reports["paired_effects"]:
        if r["metric"] != "success" or not r["pairs"]:
            continue
        group = [c for c in reports["paired_lifts"]
                 if all(c[k] == r[k] for k in ("contrast", "seed", "subset"))]
        assert len(group) == 4
        assert sum(c["cell_n"] for c in group) == r["pairs"]
        assert sum(c["success_difference_n"] for c in group) == r["difference_n"]
        assert sum(c["contribution_pp"] for c in group) == pytest.approx(r["delta_pp"], abs=1e-9)


def test_exact_interaction_terms_and_metrics():
    groups = contrasts(MODES)
    assert groups["I_long"] == ("NF", "NF_CUR", "D", "D_CUR")
    assert groups["I_short"] == ("NF_SHORT", "NF_CUR", "D_SHORT", "D_CUR")
    assert groups["I_sampling"] == ("NF_SHORT", "NF", "D_SHORT", "D")
    assert METRICS == ("correct_lift", "success")


def test_hardware_from_receipts_not_guesses(ledger, reports):
    assert all(r["device_group"] == "unknown" for r in reports["paired_effects"])
    evidence = list(historical_hardware(FROZEN / "reset/reset_pairs.csv", ledger))
    assert len(evidence) == len(ledger)
    assert all(r["renderer"] and r["evidence_sha256"] for r in evidence)
    assert all(r["receipt_sha256"] == ledger[r["mode"], r["seed"], r["scene"]]["receipt_sha256"] for r in evidence)


def test_public_tables_and_xlsx_against_actual_counts(ledger, tmp_path):
    out = tmp_path / "analysis"
    devices = tmp_path / "device.csv"
    write(devices, historical_hardware(FROZEN / "reset/reset_pairs.csv", ledger))
    draws = tmp_path / "draws.npz"
    build(EPISODES, out, historical_only=True, models=MODELS, renderers=devices, draws_out=draws)
    with np.load(draws, allow_pickle=False) as plan:
        assert np.array_equal(plan["indices"], sampling_plan()[0])
    paper = list(read(out / "table3.csv"))
    tex = (out / "table3.tex").read_text()
    for row, suffix in zip(paper, ("_SPAVG", "_SHORT", "_CUR"), strict=True):
        for p, title in [("V", "vision"), ("D", "direct"), ("NF", "casr")]:
            for name, field in [("correct_lift", "lift"), ("success", "sr")]:
                def total(mode):
                    return sum(int(r[name]) for (m, _, _), r in ledger.items() if m == mode)
                value = row[title+"_delta_"+field+"_pp"]
                if p + suffix not in HISTORICAL:
                    assert value == "N/A"
                    continue
                delta = 100*(total(p+suffix)-total(p))/60
                assert value == (f"{delta:+.1f}" if delta != 0 else "0.0")
                assert "$"+value+"$" in tex
    with ZipFile(out / "table3.xlsx") as book:
        assert book.testzip() is None
        parsed = {key: ET.fromstring(book.read(key)) for key in book.namelist()}
        names = [x.attrib["name"] for x in parsed["xl/workbook.xml"].findall(".//{*}sheet")]
        assert {"absolute_results", "table3", "table3_appendix", "stage_metrics"} <= set(names)
        cells = parsed["xl/worksheets/sheet1.xml"].findall(".//{*}row")
        for svg, row in zip(cells[1:], paper, strict=True):
            for cell, val in zip(svg.findall("{*}c"), row.values(), strict=True):
                if cell.attrib["t"] == "n":
                    assert float(cell.findtext("{*}v")) == float(val)
                else:
                    assert cell.findtext("{*}is/{*}t") == val
    with pytest.raises(ValueError, match="empty"):
        build(EPISODES, out, historical_only=True)


def test_offline_cpu_cli_in_fresh_directory(tmp_path):
    package = ROOT / "scripts" / "casr_direct_temporal" / "statistics"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    for name in ("first", "second"):
        command = [sys.executable, str(package), "--episodes", str(EPISODES),
                   "--out", str(tmp_path/name), "--historical-only"]
        result = subprocess.run(command, cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
        assert json.loads(result.stdout)["historical_only"]
    compare = lambda folder: {p.name: sha256(p) for p in (tmp_path/folder).iterdir()}
    assert compare("first") == compare("second")
