"""CPU-only observation and prefix checks. No model, simulator, or data files."""
from concurrent.futures import ThreadPoolExecutor
import socket

import numpy as np
import pytest
import torch

from four_policy.sim import contract as c, peer, recog_io as wire
from recog07_freeze_rollout_io import SHAPES


def ids():
    return dict(c.key(c.RECOG, "diffusion", 2, 9104), checkpoint_sha256="1"*64)


def frame(i):
    return {"observation.state": torch.full((9,), float(i)),
            **{"observation.images."+k: torch.full(shape, 10*i+j, dtype=torch.uint8)
               for j, (k, shape) in enumerate(SHAPES.items())}}


def test_recog_two_requests_and_native_prefix():
    calls = []
    base = np.arange(16*8, dtype="f").reshape(16, 8)
    g = ids()

    def predict(model, state, images, rng, *, evidence):
        t = 4*len(calls)
        ix = np.array([max(t-1, 0), t])
        assert model is None and state.shape == (2, 9)
        np.testing.assert_array_equal(state[:, 0], ix)
        assert tuple(images) == tuple(SHAPES)
        for j, (k, shape) in enumerate(SHAPES.items()):
            assert images[k].shape == (2, *shape)
            np.testing.assert_array_equal(images[k][:, 0, 0, 0], 10*ix+j)
        assert rng == c.noise_seed(c.RECOG, 9104, t)
        evidence.update(noise_seed=rng,
                        input_sha256={k: "a"*64 for k in ("observation.state", *wire.IMAGE_KEYS)},
                        feature_var={k: [1., 2.] for k in wire.IMAGE_KEYS})
        calls.append(t)
        return base+t

    a, b = socket.socketpair()
    a.settimeout(5)
    b.settimeout(5)
    with a, b, ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(peer.episode, b, g, None, predict)
        runner = wire.Runner(a, g)
        runner.consumed = True
        runner.reset()
        for i in range(8):
            actual = runner.select_action(frame(i)).numpy()
            assert actual.shape == (1, 8)
            np.testing.assert_array_equal(actual[0], base[1+i%4] + i//4*4)
        peer.finish(a, g, len(calls))
        task.result(timeout=5)
    assert calls == [0, 4] and len(runner.plans) == 2
    for j, req in enumerate(runner.requests):
        assert req["rgb_indices"] == req["touch_indices"] == [[0, 0], [3, 4]][j]
        assert req["uses_touch"] is True and req["rng"] == c.noise_seed(c.RECOG, 9104, j*4)
        np.testing.assert_array_equal(runner.chunks[j], base+j*4)
    with pytest.raises(ValueError):
        runner.reset()


def test_recog_foreign_data_and_incomplete_reply():
    data = {k: np.zeros((2, *shape), "u1") for k, shape in SHAPES.items()}
    data["state"] = np.zeros((2, 9), "f")
    wire.check_inputs(data, 0)
    with pytest.raises(ValueError):
        wire.check_inputs(dict(data, goal=np.array([0])), 0)
    with pytest.raises(ValueError):
        wire.check_inputs(dict(data, state=np.zeros((2, 8), "f")), 0)
    data["gsmini_right"][1, 0, 0, 1] = 1
    with pytest.raises(ValueError, match="padding"):
        wire.check_inputs(data, 0)
    g = ids()
    with pytest.raises(ValueError, match="clock"):
        wire.route(g, 1)
    with pytest.raises(ValueError, match="clock"):
        wire.route(g, 552)
    with pytest.raises(ValueError, match="peer mismatch"):
        wire.infer(g, 4, dict(wire.route(g, 8), **data), None, None)

    def truncated(*args, evidence):
        evidence.update(noise_seed=args[-1],
                        input_sha256={k: "a"*64 for k in ("observation.state", *wire.IMAGE_KEYS)},
                        feature_var={k: [1., 2.] for k in wire.IMAGE_KEYS})
        return np.zeros((4, 8), "f")

    with pytest.raises(ValueError, match="all 16"):
        wire.infer(g, 4, dict(wire.route(g, 4), **data), None, truncated)
