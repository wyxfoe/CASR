"""CPU contract fixtures. No simulator, model or socket needed."""
from collections import deque
from itertools import product

import numpy as np
import pytest

from adaptive_lab_archive import (MODES, SEEDS, TASK, checked_packet, identity, inputs, key,
                                  prediction, publish, s3_state)


def test_development_keys_and_peer():
    keys = [key(dict(mode=m, seed=s, scene=c)) for m, s, c in product(MODES, range(3), SEEDS)]
    assert len({tuple(k.values()) for k in keys}) == 60
    job = keys[0]
    reply = dict(**job, checkpoint_sha256="1"*64, revision="f"*40)
    assert identity(job, reply) == reply
    for mutation in [dict(task="grasp_classify"), dict(seed=True), dict(seed=3), dict(scene=8799),
                     dict(scene=8805), dict(mode="IS"), dict(scene=8801), dict(checkpoint_sha256="0"*64)]:
        with pytest.raises(ValueError):
            identity({**job, **mutation}, reply)
    assert job["task"] == TASK


def test_s3_sensor_order_and_units():
    q = np.arange(9, dtype="f")
    q[7:9] = [.007, .021]
    frames = [np.full(shape, value, np.uint8) for shape, value in zip(
        [(270, 480, 3)]*2 + [(240, 320, 3)]*2, [3, 7, 11, 19])]
    x, rgb, pad = inputs(q, frames)
    np.testing.assert_array_equal(x[:7], q[:7])
    assert x.dtype == np.float32 and x[7] == np.float32(float(q[7])/.04)
    assert rgb.shape == (2, 256, 256, 3) and pad.shape == (2, 28, 16)
    assert list(rgb[:, 0, 0, 0]) == [3, 7] and list(pad[:, 0, 0]) == [11, 19]
    assert q[7] == np.float32(.007)


def fixture_pack(history):
    rows = [history[0]]*(32-len(history)) + history
    return dict(state=rows[-1][0], length=np.int64(len(history)-1),
                rgb=np.stack([a[1] for a in rows[::2] + [rows[-1]]]),
                touch=np.stack([a[2] for a in rows]))


@pytest.mark.parametrize("t", [0, 8, 16, 24, 32, 296])
def test_partial_history(t):
    h = deque(((np.full(8, i, "f"), np.uint8(i % 256), np.uint8(i % 256))
               for i in range(t+1)), maxlen=32)
    packet, audit = checked_packet(h, t, fixture_pack)
    np.testing.assert_array_equal(audit["rgb_idx"], np.maximum(0, t-np.r_[31:0:-2, 0]))
    np.testing.assert_array_equal(audit["touch_idx"], np.maximum(0, t-np.arange(31, -1, -1)))
    assert audit["length"] == min(t, 31)
    assert packet["state"][0] == t
    with pytest.raises(ValueError):
        checked_packet(h, t, lambda seq: dict(fixture_pack(seq), actor="secret"))


def test_invalid_prediction_and_exclusive_receipt(tmp_path):
    x = dict(gates=np.zeros((20, 16, 3), "f"), target=np.zeros((16, 8), "f"),
             noise=np.ones((16, 8), "f"), latency_ms=45.0)
    x["gates"][:, :, 1] = -1
    assert prediction(x)["predicted"].shape == (16, 8)
    x["noise"][2, 3] = np.nan
    with pytest.raises(ValueError):
        prediction(x)
    path = tmp_path / "completed.json"
    publish(path, {"success": False})
    with pytest.raises(FileExistsError):
        publish(path, {"success": True})
    assert "false" in path.read_text()


def test_s3_scalar_rounding_and_clamp():
    probe = np.zeros(8, "f")
    for metres in (-.001, .00650001, .00700136, .048):
        probe[7] = metres
        expected = np.float32(np.clip(float(probe[7])/.04, 0, 1))
        assert s3_state(probe)[7] == expected
        assert probe[7] == np.float32(metres)
