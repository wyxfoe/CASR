import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import campaign_shared as s


def test_columns_are_selected_before_statistics():
    raw = np.arange(96, dtype=np.float32).reshape(3, 32)
    for schema, ref in [("S0", raw), ("S1", raw), ("S2", np.delete(raw, [15, 23, 31], 1)),
                        ("S3", raw[:, :8])]:
        np.testing.assert_array_equal(s.select_condition(raw, schema), ref)
        assert torch.equal(s.select_condition(torch.tensor(raw), schema), torch.tensor(ref))
        assert 7 in s.indices(schema)
    with pytest.raises(ValueError):
        s.select_condition(raw[:, :29], "S2")
    with pytest.raises(ValueError):
        s.indices("S4")


def test_strict_threshold_and_physical_zero():
    c = torch.zeros(1, 32)
    c[:, [7, 14, 15, 23, 31]] = torch.tensor([10., 11., 9., -5.01, 9.1])
    norm = dict(cm=torch.full((32,), 2.), cs=torch.full((32,), 2.))
    expected = s.standardize(c, norm, "S0")
    assert expected[0, 15] == 3.5 and expected[0, 23] < -3.5
    adj = expected.clone()
    adj[:, [23, 31]] = -1.
    assert torch.equal(s.standardize(c, norm, "S1"), adj)
    for schema in ["S2", "S3"]:
        stats = {k: s.select_condition(v, schema) for k, v in norm.items()}
        assert torch.equal(s.standardize(c, stats, schema), s.select_condition(expected, schema))
        with pytest.raises(ValueError):
            s.standardize(c, norm, schema)


def test_evaluation_allowlist(tmp_path):
    assert len(s.JOBS) * len(s.SCENES) == 25
    with pytest.raises(ValueError):
        s.job_spec("test", "a_parallel", "b"*40, "a"*64)
    with pytest.raises(ValueError):
        s.job_spec("test", "b_s2", "b"*40)
    spec = s.job_spec("test", "a_query", "b"*40)
    target = tmp_path / "job.json"
    target.write_text(json.dumps(spec))
    assert s.read_job(target) == spec
    for field, bad in [("mode", "hybrid"), ("schema", "S2"), ("variant", "native"),
                       ("train_seed", 1), ("scenes", [8801]), ("indices", list(range(29)))]:
        target.write_text(json.dumps(dict(spec, **{field: bad})))
        with pytest.raises(ValueError):
            s.read_job(target)
