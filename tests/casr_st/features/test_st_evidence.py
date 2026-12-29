"""Independent cache receipts and byte-level replay checks with CPU fixtures."""
from hashlib import sha256

import numpy as np
import pytest

from scripts.casr_st.features import cache_plan, source_check


def test_plan_verifies_the_long_receipt_and_derives_new_rgb_indices():
    n = 41
    row = dict(ordinal=0, seed=123, split="train", count=n, frames=n+15, sha256="source")
    part = dict(n=n, split="train", sha256="part")
    ids = [[123, t] for t in range(n)]
    old = [[max(0, t - i) for i in range(31, 0, -2)] + [t] for t in range(n)]
    new = [[max(0, t - i) for i in range(16, -1, -1)] for t in range(n)]
    pads = [[max(0, t - i) for i in range(31, -1, -1)] for t in range(n)]
    receipt = dict(**part, ordinal=0, episode=123, source_sha256="source", rgb="rgb",
                   pads="pads", ids=cache_plan.array_sha(np.array(ids, np.int64)),
                   rgb_indices=cache_plan.array_sha(np.array(old, np.int64)),
                   touch_indices=cache_plan.array_sha(np.array(pads, np.int64)),
                   state="state", target="target")
    expected = cache_plan._row(row, part, receipt)
    assert expected["rgb_indices"] == cache_plan.array_sha(np.array(new, np.int64))
    assert expected["long_rgb_indices"] == receipt["rgb_indices"] != expected["rgb_indices"]
    for key in ("state", "target", "ids", "touch_indices", "source_sha256"):
        assert expected[key] == receipt[key]
    for key in ("source_sha256", "rgb_indices", "touch_indices", "ids", "sha256"):
        with pytest.raises(ValueError, match="Long evidence mismatch"):
            cache_plan._row(row, part, dict(receipt, **{key: "wrong"}))


def test_cache_rejects_unregistered_long_bank(tmp_path):
    (tmp_path / "complete.json").write_text('{"task":"recog07"}')
    with pytest.raises(ValueError, match="wrong Long bank"):
        cache_plan.short_plan(tmp_path)


def test_replay_compares_bytes_even_for_numerically_equal_state(tmp_path):
    path = tmp_path / "probe.npz"
    np.savez(path, state=np.array([-0.0], dtype=np.float32))
    with pytest.raises(ValueError, match="wrong Short replay state"):
        source_check._check_replay(path, {"state": np.zeros(1, dtype=np.float32)})


def test_actual_packet_bytes_across_replans_and_same_shape_wrong_replay(tmp_path):
    clock = np.arange(37, dtype=np.uint8)
    rgb = np.broadcast_to(clock[:, None, None, None, None], (37, 2, 256, 256, 3))
    pads = np.broadcast_to(clock[:, None, None, None], (37, 2, 28, 16))
    q = np.broadcast_to(clock[:, None], (37, 9)).astype(np.float32)
    ticks = (0, 4, 32, 36)
    rows = {}
    for sampling in ("long", "short"):
        stream = source_check._packets(q, rgb, pads, ticks, sampling, ("V", "NF"))
        for t, (packet, row) in zip(ticks, stream, strict=True):
            step = 2 if sampling == "long" else 1
            past = [max(0, t - 1 - step * i) for i in reversed(range(16))]
            assert packet["rgb"][:, 0, 0, 0, 0].tolist() == past + [t]
            assert packet["touch"][:, 0, 0, 0].tolist() == [max(i, 0) for i in range(t-31, t+1)]
            assert row["input_sha256"]["state"] == cache_plan.array_sha(q[t])
            rows[sampling] = packet
    # The actual shape and all non-RGB inputs are identical across the two windows.
    for k in ("touch", "state", "length"):
        np.testing.assert_array_equal(rows["long"][k], rows["short"][k])
    for sampling in ("long", "short"):
        path = tmp_path / f"{sampling}.npz"
        np.savez(path, **rows[sampling])
        if sampling == "long":
            with pytest.raises(ValueError, match="wrong Short replay rgb"):
                source_check._check_replay(path, rows["short"])
        else:
            assert source_check._check_replay(path, rows["short"]) == sha256(path.read_bytes()).hexdigest()
