from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from adaptive_tac_preflight import TICKS, VAL, check_arrays, deployment, predictions
from eval_policy import window_seed


def test_pinned_inputs_and_full_horizon_tolerance(tmp_path):
    ids = np.array([(VAL, t) for t in TICKS], np.int64)
    target = np.arange(3*16*8, dtype="f").reshape(3, 16, 8)
    pred = np.zeros((4, 3, 16, 8), "f")
    pred[1:] = 1.
    path = tmp_path / "predictions.npz"
    np.savez(path, ids=ids[::-1], pred=pred, target=target[::-1])
    reference = predictions(path, ids, target)
    assert not reference.any()
    with pytest.raises(ValueError, match="target"):
        predictions(path, ids, np.roll(target, 1, axis=1))
    with pytest.raises(ValueError, match="length"):
        check_arrays({"length": np.array([0, 4, 32])}, {"length": np.array([0, 4, 31])})
    noise = np.stack([torch.randn(16, 8, generator=torch.Generator().manual_seed(
        window_seed(0, ("recog/07", VAL, t), "sample"))).numpy() for t in TICKS])
    worker = tmp_path / "worker.npz"
    response = reference.copy()
    response[1, 15, 6] = .00499
    response[2, 0, 7] = .04999
    np.savez(worker, ids=ids, target=response, noise=noise)
    assert deployment(worker, ids, reference)["passed"]
    for channel, value in [(5, .0051), (7, .0501)]:
        changed = response.copy()
        changed[0, 15, channel] = value
        np.savez(worker, ids=ids, target=changed, noise=noise)
        assert not deployment(worker, ids, reference)["passed"]
    np.savez(worker, ids=ids, target=response, noise=noise[::-1])
    with pytest.raises(ValueError, match="noise"):
        deployment(worker, ids, reference)
