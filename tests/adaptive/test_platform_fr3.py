"""Verify FR3 parity, sample identities and non-overlapping worker assignments."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def fr(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return importlib.import_module("adaptive_fr3_cache")


def test_fr3_grid_uses_actual_episode_times(fr):
    part = dict(name="ep001", episode=1, first=71, n=3, stride=8, split="train",
                lo=37, hi=104, frames=145)
    fr.check_part(part, dict(train=["ep001"]))
    with pytest.raises(ValueError):
        fr.check_part(dict(part, split="test"), dict(test=["ep001"]))
    with pytest.raises(AssertionError):
        fr.check_part(dict(part, first=68), dict(train=["ep001"]))
    with pytest.raises(AssertionError):
        fr.check_part(dict(part, hi=103), dict(train=["ep001"]))


def test_fr3_ranks_are_whole_episodes(fr):
    ranges = dict(ep001={"cap": (0, 18), "draw": (0, 11)}, ep002={"cap": (18, 36)},
                  ep003={"cap": (36, 47)}, ep004={})
    ranks = fr.assignments(ranges, 2)
    assert ranks == dict(ep001=0, ep002=1, ep003=1)
    with pytest.raises(ValueError):
        fr.assignments(ranges, 4)


@pytest.mark.parametrize("batch", (1, 3, 8))
def test_sparse_transport_overlapping_odd_offsets(fr, batch):
    t = np.arange(71, 111, 8)
    indices = np.arange(t[0]-31, t[-1]+1, dtype=np.uint8)
    touch = np.broadcast_to(indices[:, None, None, None].astype("f")/255, (len(indices), 2, 28, 16))
    existing = np.broadcast_to((t[:, None]+[-1, 0]).astype("u1")[:, :, None, None, None, None],
                               (len(t), 2, 2, 256, 256, 3))
    missing = fr.missing_times(t)
    calls = []
    def fetch(i):
        calls.append(i)
        return np.full((2, 256, 256, 3), missing[i], dtype="u1")
    n = 0
    for rgb, pad, length in fr.sparse_batches(t, existing, missing, touch, fetch, batch, 1):
        b = t[n:n+batch]
        np.testing.assert_array_equal(rgb[:, :, 1, 33, 15, 2], b[:, None]+np.r_[np.arange(-31, 0, 2), 0])
        np.testing.assert_array_equal(np.rint(pad[:, :, 0, 5, 3]*255), b[:, None]+np.arange(-31, 1))
        np.testing.assert_array_equal(length, np.full(len(b), 31))
        n += len(b)
    assert n == len(t) and sorted(calls) == list(range(len(missing)))
    with pytest.raises(AssertionError):
        next(fr.sparse_batches(t, existing, missing[1:], touch, fetch, batch, 1))


def test_pool_transport_matches_native_z_and_single_cnn_pass(fr):
    import torch
    from sim_touch_codes import token_positions
    from train_policy import FrozenTactileTokenizer
    from train_tactile_vqvae import TactileEncoder, TactileDecoder
    from tacloop.tactile_tokenizer import TemporalVQVAE

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(401)
        rest = torch.rand(2, 28, 16)
        ck = dict(enc=TactileEncoder().state_dict(), dec=TactileDecoder().state_dict(),
                  vq=TemporalVQVAE(k=4).state_dict(), no_vq=True,
                  rest=rest.reshape(1, 2, 1, 1, 28, 16), scale=.02)
        tok = FrozenTactileTokenizer(ck)
        raw = np.random.default_rng(5).integers(256, size=(32, 2, 224, 128), dtype=np.uint8)
        seen = []
        def observe(_, inputs, output):
            seen.append(output[:, -1].reshape(1, 2, 64).half())
        handle = tok.enc.register_forward_hook(observe)
        try:
            ref = tok.encode_tactile(torch.from_numpy(raw).transpose(0, 1)[None].contiguous().float()/255)
            actual, instant = fr.tactile_from_pooled(
                dict(enc=tok.enc, vq=tok.vq), rest, ck["scale"],
                torch.from_numpy(fr.pooled(raw))[None], token_positions("cpu"))
        finally:
            handle.remove()
        assert len(seen) == 2  # one call for the reference, one for both cache tensors
        assert torch.equal(ref.half(), actual)
        assert torch.equal(seen[0], instant)


def test_audit_uses_acquisition_time_for_full_history(fr):
    from adaptive_fr3_cache_audit import spans
    t = np.array([135, 143], dtype=np.int64)
    clock = np.arange(40, dtype=np.float64)/30
    clock[31:] += .02
    np.testing.assert_allclose(spans(clock, t), [[1/30+.02, 31/30+.02], [1/30, 31/30+.02]])
    clock[28] = clock[27]
    with pytest.raises(ValueError, match="clock"):
        spans(clock, t)
