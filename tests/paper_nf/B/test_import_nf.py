"""Only synthetic user inputs. No user predictions or models are required."""

from math import sqrt
from pathlib import Path

import pytest

from scripts.paper_nf.B.common import ADAPTIVE, NA, PENDING, read, write
from scripts.paper_nf.B.fr3 import LABEL
from scripts.paper_nf.B.import_nf import TEMPLATE, stage, validate_row

RESULTS = Path(__file__).resolve().parents[3] / "docs/results"


def sample(**changes):
    row = dict.fromkeys(TEMPLATE, "")
    row.update(task="FR3", subtask="Cap", split="val", mode="NF", model_version="adaptive_v1",
               label=LABEL, horizon="16", sample_count="4057", sample_unit="window", draws="4",
               aggregation="reported_micro", metric="joint_rmse", unit="mrad", value="22.13",
               granularity="summary", source="synthetic_summary")
    return row | changes


def run_stage(tmp_path, records):
    path = tmp_path / "template.csv"
    base = tmp_path / "base.csv"
    write(path, records, TEMPLATE, missing="")
    write(base, [dict(mode="V", status="verified", joint_rmse_mrad=29, gripper_rmse=.04),
                 dict(mode="NF", status="not_evaluated_in_F1")])
    original = base.read_bytes(), path.read_bytes()
    out = tmp_path / "result"
    result = stage(RESULTS, path, base, out)
    assert original == (base.read_bytes(), path.read_bytes())
    assert (out / "READY").is_file()
    return result, out


def test_empty_stays_pending(tmp_path):
    status, out = run_stage(tmp_path, [])
    assert status["status"] == PENDING and not status["accepted"]
    assert (out / "fr3_results.csv").read_bytes() == (tmp_path / "base.csv").read_bytes()


def test_summary_only_keeps_provenance(tmp_path):
    rows = [sample(unit="rad", value="0.02213"),
            sample(metric="gripper_rmse", unit="fraction", value=".056")]
    status, out = run_stage(tmp_path, rows)
    assert status["merged"] == 1 and status["quarantined"] == 0
    r = read(out / "fr3_results.csv")[-1]
    assert r["source"] == "synthetic_summary" and r["status"] == "user_reported_summary"
    assert float(r["joint_rmse_mrad"]) == pytest.approx(22.13)
    assert float(r["gripper_rmse"]) == pytest.approx(.056)
    for key in ("seed", "seeds", "weight_id", "hardware", "joint_n", "joint_low", "episodes"):
        assert r.get(key, NA) == NA
    assert read(out / "nf_user_records.csv") == rows


def test_micro_uses_all_elements(tmp_path):
    cells = [e for e in read(RESULTS / ADAPTIVE / "data/fr3_demo.csv")
             if e["task"] == "cap" and e["mode"] == "V" and e["seed"] == "0"]
    rows = []
    for i, e in enumerate(cells):
        count = int(e["windows"]) * 4 * 16 * 7
        rows.append(sample(granularity="trajectory", record_id=f"ep{int(e['episode']):03d}",
                           sample_count=e["windows"], train_seed="0", value="", aggregation="micro_sse",
                           sse=str(count * (1 if i else 81)), sse_unit="mrad2", element_count=str(count)))
    status, out = run_stage(tmp_path, rows)
    assert status["accepted"] == len(cells) and not status["quarantined"]
    row = read(out / "fr3_results.csv")[-1]
    assert int(row["episodes"]) == 22 and row["seed"] == "0"
    total = 4057 * 4 * 16 * 7
    expected = sqrt(sum(float(r["sse"]) for r in rows) / total)
    assert float(row["joint_rmse_mrad"]) == pytest.approx(expected)
    assert int(row["joint_n"]) == total and row["status"] == "user_sse_checked"
    assert expected != pytest.approx((9 + len(cells) - 1) / len(cells))


@pytest.mark.parametrize("changes", [
    dict(horizon="8"), dict(label="measured_state"), dict(split="unconfirmed"),
    dict(sample_count="4000"), dict(mode="Query"), dict(unit="pixels"), dict(value="NaN"),
    dict(value="-1"), dict(draws="1"), dict(sse="1", element_count="7", sse_unit="mrad2"),
    dict(source="unsafe/path"), dict(seed_count="1", sse="0", sse_unit="mrad2", element_count="1817536"),
])
def test_mismatch_is_rejected(changes):
    with pytest.raises(ValueError):
        validate_row(sample(**changes), {"ep000": 4057})


def test_conflicts_do_not_displace_other_tasks(tmp_path):
    rows = [sample(), sample(value="23"), sample(mode="Query"),
            sample(subtask="draw", sample_count="2890")]
    status, out = run_stage(tmp_path, rows)
    assert status["status"] == "needs_review" and status["quarantined"] == 3
    assert [int(e["line"]) for e in read(out / "nf_user_conflicts.csv")] == [2, 3, 4]
    assert read(out / "fr3_results.csv")[-1]["subtask"] == "draw"
    with pytest.raises(ValueError, match="prior NF imports"):
        stage(RESULTS, tmp_path / "template.csv", out / "fr3_results.csv", tmp_path / "second")


def test_partial_trajectory_never_becomes_a_full_validation_result(tmp_path):
    rows = [sample(train_seed="0", granularity="trajectory", record_id="ep000", sample_count="230",
                   sse="100", sse_unit="mrad2", element_count="103040", value="", aggregation="micro_sse")]
    status, out = run_stage(tmp_path, rows)
    assert not status["merged"]
    assert read(out / "nf_user_conflicts.csv")[0]["reason"] == "incomplete_trajectory_grid"


def test_optional_markers_and_pooled_sse(tmp_path):
    n = 4057 * 3 * 4 * 16
    rows = [sample(train_seed="all", seed_count="3", hardware=NA, weight_id=NA, unit="fraction",
                   metric="gripper_rmse", value="", aggregation="micro_sse", sse_unit="fraction2",
                   element_count=str(n), sse=str(n * 0.0004))]
    status, out = run_stage(tmp_path, rows)
    assert status["accepted"] == 1
    result = read(out / "fr3_results.csv")[-1]
    assert float(result["gripper_rmse"]) == pytest.approx(.02)
    assert result["weight_id"] == result["hardware"] == result["joint_rmse_mrad"] == NA
