import pytest

from four_policy.audit.common import NA, PAPER
from four_policy.audit.fr3 import KEYS, PENDING, training, ROOT
from four_policy.audit.handoff import FIELDS, handoff, storage_index


def test_missing_files_keep_validation_only():
    registry = training(ROOT)
    observations = [dict(task=t, method=PAPER[m], train_seed=str(s), file_checks="missing",
                         **dict.fromkeys(FIELDS, NA)) for t, m, s in sorted(KEYS)]
    rows = handoff(registry, observations)
    assert len(rows) == 40
    assert rows["cap", "NF", None]["storage_status"] == PENDING
    sample = rows["draw", "V", 0]
    assert sample["storage_status"] == "historical_only"
    assert sample["validation_status"] == "verified_archived_sse"
    assert sample["hash_matches"] == NA
    observations[0]["weight"] = "0" * 64
    assert handoff(registry, observations)[sorted(KEYS)[0]]["storage_status"] == "conflict"


def test_public_index_rejects_path_fields():
    with pytest.raises(ValueError, match="fields"):
        storage_index([{"directory": "/private/archive"}])
