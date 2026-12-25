"""CPU-only tests of the independent final acceptance checks."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recog07_freeze_dispatch_audit as audit


@pytest.fixture
def examples():
    records, rows = {}, []
    for i, item in enumerate(audit.expected(True)):
        name = audit.ticket_key(item)
        records[name] = dict(success=bool(i%2), steps=99, continuity=False,
                             arm_mae_mrad=1.2, receipt=f"{i:064x}")
        rows.append({k: str(v) for k, v in dict(**item, steps=99, success=i%2, official_valid=1,
                    receipt_sha256=f"{i:064x}", arm_mae_mrad=1.2, continuous=0).items()})
    return records, rows


def test_table_keys_and_outcomes(examples):
    records, rows = examples
    audit.compare(rows[::-1], records)
    with pytest.raises(ValueError, match="missing slot"):
        audit.compare(rows[:-1], records)
    with pytest.raises(ValueError, match="score table"):
        audit.compare([*rows[:-1], rows[0]], records)


@pytest.mark.parametrize("field", ["success", "official_valid", "steps", "continuous",
                                  "receipt_sha256", "train_seed", "arm_mae_mrad"])
def test_stale_or_changed_summary(examples, field):
    records, rows = examples
    rows[0][field] = "3"
    with pytest.raises(ValueError, match="score table"):
        audit.compare(rows, records)


def test_empty_budget_cannot_be_sealed(tmp_path):
    with pytest.raises(ValueError, match="wrong keys"):
        audit.check_budget(tmp_path)
    assert not list(tmp_path.iterdir())
