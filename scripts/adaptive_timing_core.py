"""Synchronized batch-one measurement primitives. No device access on import."""

from __future__ import annotations

import time

import numpy as np


# Executed prefix / control rate. FR3 offline prediction has no control deadline.
CONTROL = {"recog07": (4, 20), "univtac_grasp_classify": (8, 60)}


def budget_ms(task):
    if task in CONTROL:
        prefix, hz = CONTROL[task]
        return 1000 * prefix / hz
    return None


class Timer:
    """Measure one call on the only visible CUDA device.

    Use events only on the separate component pass. Wall time includes the
    trailing device fence. Peak counters cover this call, including its result,
    and are read before any validation, hashing or output serialization.
    """

    def __init__(self, cuda, *, events=False, now=time.perf_counter_ns):
        self.cuda = cuda
        self.now = now
        self.events = None
        if events:
            self.events = (cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
            for event in self.events:
                event.record()  # Create lazy handles before any timed interval.
            cuda.synchronize()

    def measure(self, fn, *args, **kwargs):
        cuda = self.cuda
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        allocated = cuda.memory_allocated()
        reserved = cuda.memory_reserved()
        start = self.now()
        if self.events:
            self.events[0].record()
        value = fn(*args, **kwargs)
        if self.events:
            self.events[1].record()
        cuda.synchronize()
        stop = self.now()
        row = dict(wall_ms=(stop - start) / 1e6,
                   allocated_bytes=allocated, reserved_bytes=reserved,
                   peak_allocated_bytes=cuda.max_memory_allocated(),
                   peak_reserved_bytes=cuda.max_memory_reserved())
        if self.events:
            row["cuda_ms"] = self.events[0].elapsed_time(self.events[1])
        return value, row


def distribution(values, deadline=None):
    """Linear percentiles over all requests, without trimming or per-key medians."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("expected a nonempty series of finite nonnegative durations")
    p50, p95 = np.percentile(x, [50, 95])
    stats = dict(n=len(x), p50=float(p50), p95=float(p95), maximum=float(x.max()),
                 mean=float(x.mean()))
    if deadline is not None:
        stats.update(deadline_ms=deadline, over_deadline=int(np.count_nonzero(x > deadline)))
    return stats


def summarize(rows, *, deadline=None):
    """Reduce one steady series. Report absolute and per-call incremental peaks."""
    result = {"wall_ms": distribution([r["wall_ms"] for r in rows], deadline)}
    if any("cuda_ms" in r for r in rows):
        result["cuda_ms"] = distribution([r["cuda_ms"] for r in rows])
    for name in ("allocated_bytes", "reserved_bytes"):
        peaks = [r["peak_" + name] for r in rows]
        increases = [peak - r[name] for peak, r in zip(peaks, rows)]
        if min(increases) < 0:
            raise ValueError("invalid CUDA memory high-water mark")
        result["peak_" + name] = max(peaks)
        result["max_increase_" + name] = max(increases)
    return result
