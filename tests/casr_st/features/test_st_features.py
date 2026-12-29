"""CPU checks against a rolling frame buffer and the native shared projector."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts import adaptive_sensors
from scripts.casr_st.features import spatial_average, window_indices

ROOT = Path(__file__).resolve().parents[3]


def test_numpy_only_simulator_import():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.modules["torch"] = None
from scripts.casr_st.features import window_indices, spatial_average
assert window_indices(32, visual_sampling="short")[0].tolist() == list(range(16, 33))
"""], cwd=ROOT, check=True)


@pytest.mark.parametrize("sampling", ["long", "short"])
def test_control_clock_against_rolling_buffer(sampling):
    # Build the actual stream first. Select backwards from the last past row.
    for start in (0, 73):
        ticks = np.arange(start, start + 553, dtype=np.uint16)
        rgb, touch, length = window_indices(ticks, start, visual_sampling=sampling)
        assert (rgb.shape, touch.shape, length.shape) == ((553, 17), (553, 32), (553,))
        assert rgb.dtype == touch.dtype == length.dtype == np.int64
        ring = [start] * 32
        for age, t in enumerate(ticks.tolist()):
            ring = ring[1:] + [t]
            step = 2 if sampling == "long" else 1
            past = ring[-2::-step][:16][::-1]
            assert rgb[age].tolist() == past + [t]
            assert touch[age].tolist() == ring
            assert length[age] == min(age, 31)
            assert (length[age] > 0) == (age > 0)
            if age:
                assert start <= min(past) <= max(past) < t
        if sampling == "long":
            for actual, original in zip((rgb, touch, length),
                                        adaptive_sensors.window_indices(ticks, start)):
                np.testing.assert_array_equal(actual, original)


def test_mixed_batch_and_segment_starts():
    ages = np.array([0, 1, 4, 15, 16, 30, 31, 32, 500, 0])
    starts = np.array([9, 0, 77, 3, 0, 1, 5, 0, 260, 179])
    ticks = starts + ages
    long, touch, length = window_indices(ticks, starts, visual_sampling="long")
    short, pads, counts = window_indices(ticks, starts, visual_sampling="short")
    assert long[7].tolist() == [*range(1, 32, 2), 32]
    assert short[7].tolist() == list(range(16, 33))
    assert pads[7].tolist() == list(range(1, 33))
    np.testing.assert_array_equal(touch, pads)
    np.testing.assert_array_equal(length, counts)
    for i, (t, start) in enumerate(zip(ticks, starts)):
        for sampling, rows in (("long", long), ("short", short)):
            v, z, n = window_indices(t, start, visual_sampling=sampling)
            assert isinstance(n, np.int64) and n == length[i] == min(31, ages[i])
            assert v.shape == (17,) and z.shape == (32,)
            np.testing.assert_array_equal(v, rows[i])
            np.testing.assert_array_equal(z, pads[i])
            # Translate the truncated 32-row ring back to absolute ticks.
            base = max(int(start), int(t) - 31)
            ring_v, ring_z, ring_n = window_indices(int(t) - base, visual_sampling=sampling)
            np.testing.assert_array_equal(ring_v + base, v)
            np.testing.assert_array_equal(ring_z + base, z)
            assert ring_n == n


@pytest.mark.parametrize("t,start", [
    (-1, 0), (1, -1), (1, 2), (True, 0), (1, False), (3.0, 0), (4, 0.0),
    ([1, 3], [0, 4]), ([1, 2], [0]), (1, [0]), ([[1]], 0), (np.uint64(2**63), 0),
])
def test_reject_invalid_clocks(t, start):
    with pytest.raises(ValueError):
        window_indices(t, start, visual_sampling="short")


def test_sampling_is_explicit():
    with pytest.raises(TypeError):
        window_indices(4)
    with pytest.raises(TypeError):
        window_indices(4, 0, "short")
    for invalid in ("SHORT", "V_SHORT", "avg", "", None, 1, ["short"]):
        with pytest.raises(ValueError):
            window_indices(4, visual_sampling=invalid)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_spatial_means_preserve_groups_and_precision(dtype):
    # Separate camera, temporal slot, cell, batch and channel information.
    token = torch.arange(64)[None, :, None]
    channel = torch.arange(1024)[None, None, :]
    x = (torch.arange(2)[:, None, None] * 8 + (token // 32) * 4
         + (token // 16 % 2) * 2 + (token % 16) / 16
         + (channel % 8) / 32 + (token % 16 == 3) / 16).to(dtype)
    before = x.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = spatial_average(x)
    assert torch.equal(x, before) and y.data_ptr() != x.data_ptr()
    assert y.dtype == torch.float32 and y.shape == x.shape and y.device == x.device
    for left in (0, 16, 32, 48):
        expected = x[:, left:left+16].double().mean(1, keepdim=True).float()
        assert torch.equal(y[:, left:left+16], expected.expand(-1, 16, -1))
    assert y[:, ::16, 0].unique().numel() == 8
    assert not torch.equal(y, y.half().float())


def test_noncontiguous_gradient_stays_in_one_camera_and_time():
    x = torch.ones(2, 1024, 64, requires_grad=True)
    spatial_average(x.transpose(1, 2))[1, 41, 27].backward()
    expected = torch.zeros_like(x)
    expected[1, 27, 32:48] = 1 / 16
    assert torch.equal(x.grad, expected)


def test_only_past_content_changes_before_native_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from scripts.adaptive_policy import Projector

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(702)
        memory = Projector()
        current, past = torch.randn(2, 2, 64, 1024).half().unbind()
        clips = []
        handle = memory.proj.register_forward_pre_hook(lambda _, args: clips.append(args[0]))
        try:
            original = memory(current, past)
            now, history = memory(current, spatial_average(past))
        finally:
            handle.remove()
        assert len(clips) == 2
        assert torch.equal(clips[0][:, :, :2].reshape_as(past), past.float())
        expected_now = current.float().view(2, 2, 2, 16, 1024).mean(2)
        assert all(torch.equal(x[:, :, 2], expected_now) for x in clips)
        assert torch.equal(clips[1][:, :, :2].reshape_as(past), spatial_average(past))
        assert now.shape == (2, 32, 512) and history.shape == (2, 64, 512)
        assert torch.equal(now, original[0]) and not torch.equal(history, original[1])
        for group in history.split(16, dim=1):
            # Once content is constant, only the original grid embedding varies.
            delta = memory.pos_emb - memory.pos_emb[:1]
            assert delta.abs().max() > 0
            torch.testing.assert_close(group - group[:, :1], delta.expand_as(group),
                                       atol=2e-7, rtol=0)
        assert all(torch.equal(a, b) for a, b in zip(original, memory(current, past)))


@pytest.mark.parametrize("shape", [(64, 1024), (2, 32, 1024), (2, 64, 512), (2, 2, 2, 16, 1024)])
def test_spatial_rejects_wrong_layout(shape):
    with pytest.raises(ValueError):
        spatial_average(torch.zeros(shape))
