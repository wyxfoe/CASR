"""Even a fully drained queue has field names and can be cross-checked on CPU."""
import csv

from scripts.fig6.replay.common import write_rows


def test_zero_candidates_still_get_a_ledger(tmp_path):
    path = tmp_path / "resume.csv"
    fields = ["job_id", "status", "source_job_id"]
    write_rows(path, [], columns=fields)
    with path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == fields
        assert not list(reader)
