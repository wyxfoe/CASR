"""Small CPU checks for lossless FR3 transport, disjoint from any real split."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def source(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return importlib.import_module("adaptive_fr3_cache_source")


def test_unique_missing_frames(source):
    t = np.arange(167, 240, 8)
    missing = source.missing_times(t)
    past = t[:, None] - np.arange(31, 0, -2)
    np.testing.assert_array_equal(np.union1d(missing, t-1), np.unique(past))
    assert not np.isin(missing, np.r_[t, t-1]).any()
    assert missing.min() == t[0]-31


def test_dit02_fractional_pad_means(source):
    import torch
    raw = np.random.default_rng(18).integers(256, size=(9, 2, 224, 128), dtype=np.uint8)
    result = source.pooled(raw)
    expected = torch.nn.functional.avg_pool2d(torch.from_numpy(raw).float()/255, 8)
    np.testing.assert_array_equal(result, expected.numpy())
    assert result.dtype == np.float32 and (np.round(result*255) != result*255).any()
    # Recreate the separate pretraining reduction, whose operation order differs.
    stats = np.empty_like(result)
    source.train_coarse(stats, raw)
    ref = raw.reshape(9, 2, 28, 8, 16, 8).astype("f").mean((3, 5)) / 255
    np.testing.assert_array_equal(stats, ref)
    with pytest.raises(ValueError):
        source.pooled(stats)


def test_atomic_cache_file(source, tmp_path):
    output = tmp_path / "subdir" / "part.json"
    source.save_json(output, {"value": 1})
    first = output.read_bytes()
    with pytest.raises(FileExistsError):
        source.save_json(output, {"value": 2})
    assert output.read_bytes() == first
    with pytest.raises(ValueError):
        source.save_json(tmp_path/"nan.json", {"bad": np.nan})
    assert not (tmp_path/"nan.json").exists()
