"""CPU audit of transport, decision times and actual FR3 history spans.

Run before dispatch or on receipt. All checks use the original development
split and read only index/segment metadata, numeric tensors and staged files.
Optional --raw additionally compares complete train/val example segments.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from adaptive_fr3_cache import NUMERIC, TASKS, missing_times, raw_batches, sparse_input
from adaptive_fr3_cache_source import INDEX_SHA, array_sha, save_json
from adaptive_fr3_cache_core import read
from fr3_subtasks import archive_signature, frame_ids, sha
from fr3_vt_data import mapping, read_reference, require


def spans(clock, times):
    """Measured acquisition ages, not nominal ticks and not a contact clock."""
    require(len(clock) == times[-1]-times[0]+32 and np.all(np.diff(clock) > 0),
            "bad acquisition clock")
    i = times - times[0] + 31
    return np.column_stack([clock[i]-clock[i-1], clock[i]-clock[i-31]])


def compare_raw(raw, vt, root, files, name, task, part):
    from tacloop.data import _FrameReader
    path = raw/(name+".npz")
    require(archive_signature(path) == part["archive"], "different original archive")
    bank = np.load(vt/task/"rgb.npy", mmap_mode="r", allow_pickle=False)
    state, target, batches, _ = sparse_input(task, part, (root, files, bank), 4, 1)
    times = part["first"] + 8*np.arange(part["n"])
    with np.load(path, allow_pickle=False) as src:
        np.testing.assert_array_equal(state, src["state"][times])
        np.testing.assert_array_equal(target, src["action"][times[:, None]+np.arange(1, 17)])
    count = 0
    with ZipFile(path) as z, z.open("cams.npy") as cams, z.open("tactile.npy") as pads:
        expected = raw_batches(times, _FrameReader(cams), _FrameReader(pads), 4)
        for original, packed in zip(expected, batches, strict=True):
            for x, y in zip(original, packed):
                # Comparing byte digests avoids materializing a full image-sized error mask.
                require(x.shape == y.shape and x.dtype == y.dtype and array_sha(x) == array_sha(y),
                        f"raw mismatch in {task}/{name}")
            count += len(original[0])
    require(count == part["n"], "incomplete raw audit")
    return dict(episode=name, windows=count, exact=["rgb", "touch", "length", "state", "target"])


def audit(index_root, extra, vt, raw=None):
    idx = read_reference(index_root)
    ranges, ids = mapping(idx)
    complete = read(extra/"complete.json")
    require(complete["index_sha256"] == INDEX_SHA and set(complete["tasks"]) <= set(TASKS),
            "wrong FR3 source")
    output = {"complete_sha256": sha(extra/"complete.json"), "tasks": {}}
    found = set()
    for task in complete["tasks"]:
        with np.load(vt/task/"windows.npz", allow_pickle=False) as z:
            state, target = z["state"][:, 1], z["target"]
            np.testing.assert_array_equal(z["ids"], ids[task])
        require(tuple(array_sha(x) for x in [ids[task], state, target]) == NUMERIC[task],
                "wrong VT numeric reference")
        distances = defaultdict(list)
        checks, size, frames = {}, 0, 0
        for split in ("train", "val"):
            for name in idx["split"][split]:
                if task not in ranges[name]:
                    continue
                a, b = ranges[name][task]
                rec = idx["records"][name]
                j = TASKS.index(task)
                times = frame_ids(*rec["bounds"][j:j+2])
                key = task + "/" + name + ".npz"
                m = complete["files"][key]
                path = extra/key
                require((a, b, split) == (m["start"], m["stop"], m["split"]) and
                        m["bytes"] == path.stat().st_size and m["sha256"] == sha(path), key)
                with np.load(path, allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["ids"], ids[task][a:b])
                    np.testing.assert_array_equal(f["state"], state[a:b])
                    np.testing.assert_array_equal(f["target"], target[a:b])
                    np.testing.assert_array_equal(f["times"], missing_times(times))
                    distances[split].append(spans(f["clock"], times))
                if raw is not None and split not in checks:
                    part = dict(rec, episode=int(name[2:]), first=int(times[0]), n=len(times),
                                name=name, start=a, stop=b, stride=8)
                    checks[split] = compare_raw(raw, vt, extra, complete["files"], name, task, part)
                found.add(key)
                size += m["bytes"]
                frames += m["frames"]
        result = dict(bytes=size, supplemental_frame_pairs=frames, raw=checks)
        for split, rows in distances.items():
            dt = np.concatenate(rows)
            require(len(dt) == idx["totals"][split][task]["windows"], "missing windows")
            result[split] = dict(segments=len(rows), windows=len(dt),
                                 quantiles=[0, .5, .95, 1],
                                 age1_seconds=np.quantile(dt[:, 0], [0, .5, .95, 1]).tolist(),
                                 age31_seconds=np.quantile(dt[:, 1], [0, .5, .95, 1]).tolist())
        output["tasks"][task] = result
        print(task, size, result["train"], result["val"], flush=True)
    require(found == set(complete["files"]) and
            sum(x["bytes"] for x in output["tasks"].values()) == complete["bytes"], "unexpected files")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "extra", "vt", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    save_json(args.out, audit(args.index, args.extra, args.vt, args.raw))
