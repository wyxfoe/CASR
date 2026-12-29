"""Print an independent Short index plan. No bank files are created or modified.

Run from the repository root with
`python -m scripts.casr_st.features.cache_plan --long PATH/TO/cache/recog07`.
The input is the sealed Adaptive Long manifest and its small JSON receipts.
The output contains expected hashes, never a completion marker.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import read, require, sha
from . import window_indices

# index_sha256 in adaptive_20261229_013742/data/data_splits.csv, Recog 07.
LONG_SHA = "9d56c76fe47561df98f6d7191a0d6ad7599e9efa4bbef39c75dc72d3fe34a5bc"


def array_sha(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def reference_windows(n):
    """Independent chronological 32-row buffers, including repeated reset rows."""
    ticks = np.arange(n, dtype=np.int64)
    touch = np.lib.stride_tricks.sliding_window_view(np.pad(ticks, (31, 0), "edge"), 32)
    long = np.column_stack((touch[:, :-1:2], ticks))
    short = touch[:, -17:]
    return {"long": long, "short": short}, touch, ticks - touch[:, 0]


def _row(row, shard, receipt):
    n, episode = row["count"], row["seed"]
    ticks = np.arange(n, dtype=np.int64)
    ids = np.column_stack((np.full_like(ticks, episode), ticks))
    rgb, touch, length = reference_windows(n)
    for sampling, expected in rgb.items():
        actual = window_indices(ticks, visual_sampling=sampling)
        for x, y in zip(actual, (expected, touch, length), strict=True):
            require(x.dtype == np.int64 and np.array_equal(x, y),
                    f"unexpected {sampling} source indices for {episode}")
    require(receipt["episode"] == episode and receipt["ordinal"] == row["ordinal"]
            and receipt["split"] == row["split"] == shard["split"]
            and receipt["n"] == n == shard["n"] == row["frames"] - 15
            and receipt["sha256"] == shard["sha256"]
            and receipt["source_sha256"] == row["sha256"]
            and receipt["ids"] == array_sha(ids)
            and receipt["rgb_indices"] == array_sha(rgb["long"])
            and receipt["touch_indices"] == array_sha(touch),
            f"Long evidence mismatch for {episode}")
    common = {k: receipt[k] for k in ("ordinal", "episode", "split", "n", "source_sha256",
                                      "ids", "state", "target", "rgb", "pads", "touch_indices")}
    return dict(**common, long_rgb_indices=receipt["rgb_indices"],
                rgb_indices=array_sha(rgb["short"]), length=array_sha(length))


def short_plan(folder):
    """Bind per-episode targets to the original plan, worker and evidence hashes."""
    require(sha(folder / "complete.json") == LONG_SHA, "wrong Long bank")
    bank = read(folder / "complete.json")
    require(sha(folder / "plan.json") == bank["plan_sha256"], "wrong Long plan")
    plan = read(folder / "plan.json")
    evidence = {}
    for worker, expected in bank["metadata"]["workers"].items():
        path = folder / "workers" / f"{worker}.json"
        require(sha(path) == expected, f"wrong worker {worker}")
        evidence.update(read(path)["rows"])
    rows = []
    for i, (row, shard) in enumerate(zip(plan["rows"], bank["shards"], strict=True)):
        path = folder / "evidence" / f"part{i:03d}.json"
        require(i == row["ordinal"] and sha(path) == evidence[row["seed"]],
                f"wrong Long receipt {i}")
        rows.append(_row(row, shard, read(path)))
    # The same Short bank serves both parents. Only past is re-encoded.
    return dict(task="recog07", visual_sampling="short", consumers=["V_SHORT", "NF_SHORT"],
                destination="short/cache/recog07", long_bank_sha256=LONG_SHA,
                long_plan_sha256=bank["plan_sha256"], split_sha256=bank["split_sha256"],
                ntrain=bank["ntrain"], nval=bank["nval"], hz=plan["hz"],
                past_offsets=list(range(-16, 0)), current_offsets=plan["current_offsets"],
                touch_offsets=plan["touch_offsets"], cameras=plan["cameras"], fingers=plan["fingers"],
                sensor_sha256=bank["sensor_sha256"], jepa=plan["jepa"], ae=plan["ae"],
                train_stats_sha256=bank["metadata"]["splits"]["train"]["stats_sha256"],
                reuse_after_byte_check=["current", "touch", "instant", "ids", "length", "state", "target"],
                rebuild_from_continuous_rgb=["past", "replay.npz"],
                replay_episode=1201007, replay_ticks=[0, 4, 52], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", type=Path, required=True)
    print(json.dumps(short_plan(parser.parse_args().long), sort_keys=True, indent=2))
