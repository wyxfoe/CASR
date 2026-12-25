"""Reject incomplete or altered CSV inputs before any figure can be rendered."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from campaign_shared_plan import sha, write
from s3_probe_check import keyed
from s3_probe_figures import load_tables


def test_unique_csv_keys():
    row = {"mode": "query", "scene": "8801", "draw": "0"}
    assert len(keyed([row, dict(row, draw="1")], *row)) == 2
    with pytest.raises(ValueError, match="duplicate"):
        keyed([row, row], *row)


def test_incomplete_plot_input(tmp_path):
    write(tmp_path / "checks.json", dict(stage="vision-rest", verified_keys=160, missing={}))
    with pytest.raises(ValueError, match="complete"):
        load_tables(tmp_path)


def test_changed_csv(tmp_path):
    src = tmp_path / "initial_steps.csv"
    src.write_text("scene,k\n8800,8\n")
    write(tmp_path / "checks.json", dict(stage="all", verified_keys=480, missing={}, files={src.name: sha(src)}))
    src.write_text("scene,k\n8800,9\n")
    with pytest.raises(ValueError, match="changed table"):
        load_tables(tmp_path)
