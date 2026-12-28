"""Synthetic CUDA accounting and wall clocks, no accelerator or policy needed."""

import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from adaptive_timing_core import Timer, budget_ms, distribution, summarize


class Device:
    """Elapsed time ticks in microseconds. Work becomes visible at the next fence."""
    def __init__(self):
        self.us = 0
        self.pending = 100
        self.event_count = 0
        self.allocated = 32
        self.peak = 500

    def Event(self, *, enable_timing):
        assert enable_timing
        self.event_count += 1
        device = self

        class Event:
            def record(self):
                self.at = device.us + device.pending

            def elapsed_time(self, other):
                assert device.pending == 0
                return (other.at - self.at) / 1000
        return Event()

    def synchronize(self):
        self.us += self.pending + 2
        self.pending = 0

    def reset_peak_memory_stats(self):
        assert not self.pending
        self.us += 100
        self.peak = self.allocated

    def memory_allocated(self):
        return self.allocated

    def memory_reserved(self):
        return 256

    def max_memory_allocated(self):
        return self.peak

    def max_memory_reserved(self):
        return 256

    def now(self):
        return self.us * 1000

    def launch(self, value, *, micros, peak):
        self.pending += micros
        self.peak = peak
        return value


def test_uninstrumented_wall_includes_final_fence_and_excludes_previous_work():
    device = Device()
    timer = Timer(device, now=device.now)
    value, sample = timer.measure(device.launch, "action", micros=798, peak=224)
    assert value == "action"
    assert sample == dict(wall_ms=0.8, allocated_bytes=32, reserved_bytes=256,
                          peak_allocated_bytes=224, peak_reserved_bytes=256)
    assert device.event_count == 0
    # Cold and earlier peaks must not leak into the next independent sample.
    _, second = timer.measure(device.launch, None, micros=398, peak=48)
    assert second["wall_ms"] == 0.4 and second["peak_allocated_bytes"] == 48


def test_component_events_reused_and_peaks_relative_to_each_start():
    device = Device()
    timer = Timer(device, events=True, now=device.now)
    _, first = timer.measure(device.launch, None, micros=1000, peak=160)
    device.allocated = 128
    _, second = timer.measure(device.launch, None, micros=3000, peak=200)
    assert device.event_count == 2
    result = summarize([first, second])
    assert result["wall_ms"]["p50"] == pytest.approx(2.002)
    assert result["cuda_ms"]["p50"] == 2
    assert result["peak_allocated_bytes"] == 200
    assert result["max_increase_allocated_bytes"] == 128
    assert result["max_increase_reserved_bytes"] == 0
    with pytest.raises(ValueError):
        summarize([dict(first, peak_reserved_bytes=0)])


def test_no_trimming_or_deadline_rounding():
    assert budget_ms("recog07") == 200
    assert budget_ms("draw") is None
    x = budget_ms("univtac_grasp_classify")
    assert x == 8000 / 60
    stats = distribution([1, 2, x, 10000], x)
    assert stats["n"] == 4 and stats["over_deadline"] == 1
    assert stats["p95"] == pytest.approx(0.15 * x + 0.85 * 10000)
    assert stats["maximum"] == 10000
    assert "over_deadline" not in distribution([0])


@pytest.mark.parametrize("values", [[], [-1], [math.nan], [1, math.inf], [[0]]])
def test_reject_invalid_times(values):
    with pytest.raises(ValueError):
        distribution(values)
