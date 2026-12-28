"""Materialize Adaptive FR3 frozen inputs on the exact dit02 decision grid.

prepare --index I --ae tactile_ae_v3.pt --cache C --shards N
build --raw ARCHIVES --cache C --shard K --batch 16 --device cuda:0
build --extra PACK1 --extra PACK2 --vt OLD_VT_CACHE --cache C --shard K
reduce --cache C
verify --cache C

Use one build variant. Add --tasks draw dispense gauze (or another subset) to
each invocation to release individual task groups as sources become available.
"""
from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import adaptive_fr3_cache_core as core
from adaptive_fr3_cache_source import (
    AGES, CAMERAS, INDEX_SHA, array_sha, decode_pair, missing_times, pooled,
)
from fr3_subtasks import TASKS, archive_signature, frame_ids, partitions, sha, vectors
from fr3_vt_data import mapping, read_reference, require

# Ordered [episode,t], current state and absolute command tensors. Computed
# independently from the verified VT numeric banks which match dit02.
NUMERIC = {
    "cap": ("361619d03216d7c2631ac54fb645567f7dd9e9c1481f1a81a93e79ad33ea13db",
            "817371d4ffd417711472b81a8e91168aa022aa44dd4cf15c155ef08cb6bdf428",
            "dba186f5a5169abcff0d0862a0fbc5bc40a64c8bb0d5f26dbc11b9c002f0c3b9"),
    "draw": ("32a221203f24d913f128829727c28aa3e176648566984da86350fcab5151be5b",
             "835d5e2e98672ac2095ee8142feb2b392b3ad0c4fa629566a985f1d9c9fb6e55",
             "778e1c18b0b222cc83241b2a6c2e203552bfbec6e2820d1124824bc7b43339c1"),
    "dispense": ("7d1aeb4132940db24610da3b4895d1d31a494d26e07fb60cf3a8b9fe9d3eb527",
                 "9928c8146b3363f8937e0f785092d656112b58e577095a0d2495950136562dba",
                 "47bd762214e920903e2fdc282d3c446b754850bad51a7e2c347ed1612b44387e"),
    "gauze": ("7277fb997f767173b81c07b376472401a388c25d2f1d287eecec4f701b82954f",
              "5068dda37f063b18e6caa9b89fdbc2cb59259f502cbe89c1758b47c122f9ed8c",
              "bac209c76f33bd26d5e01c9a405358334b70e82db7af20188c8cfcfad6c6e0de"),
}
FRAMES = np.r_[-AGES, 0]
TOUCH = np.arange(-31, 1)


def tactile_from_pooled(net, rest, scale, touch, positions):
    """Run the original continuous AE starting immediately after avg_pool2d.

    FR3 transport stores this exact FP32 tensor. Recog/Uni uint8 inputs instead
    require expansion and pooling in adaptive_sensors, which would round FR3.
    """
    from sim_touch_codes import expand_tokens

    b = len(touch)
    x = (touch.transpose(1, 2).contiguous() - rest[None, :, None]) / scale
    spatial = net["enc"](x.reshape(2*b, 32, 1, 28, 16))
    z = net["vq"].encoder(spatial.transpose(1, 2)).transpose(1, 2)
    return (expand_tokens(z.reshape(b, 16, 64), positions).half(),
            spatial[:, -1].reshape(b, 2, 64).half())


class Fr3Encoder(core.Encoder):
    def __init__(self, folder, device, batch):
        super().__init__(folder, device, batch)
        from sim_touch_codes import token_positions

        self.positions = token_positions(self.dev)
        self.identity["positions_sha256"] = sha(core.ROOT/"scripts/sim_touch_codes.py")

    def __call__(self, rgb, touch, length):
        import torch
        with torch.inference_mode():
            frames = torch.as_tensor(rgb, device=self.dev)
            ticks = torch.as_tensor(length, device=self.dev)
            pads = torch.as_tensor(touch, device=self.dev)
            # Ask the shared encoder for the two independent visual paths only.
            out = self.encode(self.vm, self.net, self.rest, self.scale, frames, None, ticks, mode="V")
            out["touch"], out["instant"] = tactile_from_pooled(
                self.net, self.rest, self.scale, pads, self.positions)
            return {k: x.cpu().numpy() for k, x in out.items()}


def assignments(ranges, workers):
    """Balance by total windows. Every task in one episode goes to the same rank."""
    weights = {k: sum(b-a for a, b in items.values()) for k, items in ranges.items() if items}
    require(1 <= workers <= len(weights), "invalid worker count")
    load = [0] * workers
    ranks = {}
    for name in sorted(weights, key=lambda k: (-weights[k], k)):
        rank = load.index(min(load))
        ranks[name] = rank
        load[rank] += weights[name]
    return ranks


def prepare(args):
    require(args.index is not None, "specify the original dit02 --index directory")
    index = read_reference(args.index)
    ranges, ids = mapping(index)
    ranks = assignments(ranges, args.shards)
    frozen = core.sensor(args.ae)
    for task in args.tasks:
        j = TASKS.index(task)
        parts = []
        for split in ("train", "val"):
            for name in index["split"][split]:
                if task not in ranges[name]:
                    continue
                rec = index["records"][name]
                lo, hi = rec["bounds"][j:j+2]
                t = frame_ids(lo, hi)
                a, b = ranges[name][task]
                np.testing.assert_array_equal(ids[task][a:b, 1], t)
                require(t[0]-31 >= lo and (t % 8 == 7).all() and t[-1]+16 < hi
                        and rec["clock"]["nonpositive"] == 0, "invalid FR3 grid or clock")
                parts.append(dict(episode=int(name[2:]), name=name, split=split, start=a, stop=b,
                                  lo=lo, hi=hi, n=b-a, first=int(t[0]), stride=8, rank=ranks[name],
                                  archive=rec["archive"], frames=rec["frames"], clock=rec["clock"]))
        require(array_sha(ids[task]) == NUMERIC[task][0], "dit02 IDs changed")
        info = dict(index_sha256=INDEX_SHA, cameras=list(CAMERAS), fingers=["tactile_left", "tactile_right"],
                    nominal_hz=30, history_max_nominal_seconds=31/30, history_min_nominal_seconds=1/30,
                    state="measured follower joints (rad) and gripper_open_fraction at t",
                    target="absolute expert joint (rad) and gripper_open_fraction commands t+1..t+16",
                    pad_units="first channel; float32 avg_pool2d(uint8 / 255, 8)",
                    calibration="tactile_ae_v3, all frames in the original 174 training episodes",
                    eligibility=index["totals"]["train"][task]["episodes"],
                    validation_episodes=index["totals"]["val"][task]["episodes"],
                    history_rule="31+8k, all 32 observations and 16 targets within the same segment")
        core.prepare(args.cache, task, parts, index["split"], frozen, info, args.shards, NUMERIC[task])


def check_part(part, allowed):
    name = f"ep{part['episode']:03d}"
    require(name == part["name"] and part["split"] in ("train", "val")
            and name in allowed[part["split"]] and 0 <= part["lo"] < part["hi"] <= part["frames"],
            "unauthorized FR3 episode or segment")
    np.testing.assert_array_equal(core.times(part), frame_ids(part["lo"], part["hi"]))


def raw_batches(t, rgb, pads, batch):
    """Sequential reads with overlap handled by the repository's NPY reader."""
    for pos in range(0, len(t), batch):
        b = t[pos:pos+batch]
        lo, hi = int(b[0])-31, int(b[-1])+1
        x = rgb.read(lo, hi)[b[:, None]+FRAMES-lo]
        p = pooled(np.require(pads.read(lo, hi), requirements=["W"]))[b[:, None]+TOUCH-lo]
        yield x, p, np.full(len(b), 31, dtype="i8")


def sparse_batches(t, existing, extra, touch, fetch, batch, workers):
    """Join disjoint source rows by actual frame number, with bounded JPEG prefetch."""
    np.testing.assert_array_equal(extra, missing_times(t))
    require(existing.shape == (len(t), 2, 2, 256, 256, 3) and existing.dtype == np.uint8,
            "invalid VT image bank")
    require(touch.shape == (t[-1]-t[0]+32, 2, 28, 16) and touch.dtype == np.float32 and
            np.isfinite(touch).all() and 0 <= touch.min() <= touch.max() <= 1, "invalid pooled pads")
    lookup = {int(k): i for i, k in enumerate(extra)}
    # Every t-1 and t is already available in the original order. Only the
    # non-overlapping JPEGs need to be decoded. Keep at most two groups ahead.
    ready = {int(k+offset): existing[i, offset+1] for i, k in enumerate(t) for offset in (-1, 0)}
    active = {}
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def enqueue(pos):
            b = t[pos:pos+batch]
            index = b[:, None]+FRAMES
            for key in np.unique(index):
                k = int(key)
                if k not in ready and k not in active:
                    active[k] = pool.submit(fetch, lookup[k])
            queue.append((b, index))
        enqueue(0)
        for pos in range(0, len(t), batch):
            if pos+batch < len(t):
                enqueue(pos+batch)
            b, index = queue.popleft()
            rgb = np.empty((len(b), 17, 2, 256, 256, 3), dtype=np.uint8)
            for i, line in enumerate(index):
                for j, k in enumerate(line):
                    rgb[i, j] = ready[k] if k in ready else active[k].result()
            active = {k: future for k, future in active.items() if k >= b[-1]+8-31}
            yield rgb, touch[b[:, None]+TOUCH-(t[0]-31)], np.full(len(b), 31, dtype="i8")


def open_transport(tasks, sources, vt):
    result = {}
    require(sources and vt is not None, "provide either --raw, or --extra and --vt")
    for source in sources:
        complete = core.read(source/"complete.json")
        require(complete["index_sha256"] == INDEX_SHA and
                complete["source_sha256"] == sha(core.ROOT/"scripts/adaptive_fr3_cache_source.py"),
                "unexpected source pack protocol")
        for task in tasks:
            if task not in complete["tasks"]:
                continue
            require(task not in result, "duplicate pack for " + task)
            rgb = np.load(vt/task/"rgb.npy", mmap_mode="r", allow_pickle=False)
            result[task] = (source, complete["files"], rgb)
    require(set(result) == set(tasks), "missing source pack for one of the requested tasks")
    return result


def sparse_input(task, part, transport, batch, workers):
    from PIL import __version__ as pillow_version
    root, files, rgb = transport
    name = task + "/" + part["name"] + ".npz"
    meta = files[name]
    path = root/name
    require(meta["split"] == part["split"] and meta["start"] == part["start"]
            and meta["stop"] == part["stop"] and sha(path) == meta["sha256"], "wrong sparse payload")
    current = rgb[part["start"]:part["stop"]]
    require(array_sha(current) == meta["vt_sha256"], "VT pixel mismatch")
    with np.load(path, allow_pickle=False) as f:
        x = dict(f)
    t = core.times(part)
    np.testing.assert_array_equal(x["ids"], np.column_stack((np.full_like(t, part["episode"]), t)))
    require(len(x["offsets"]) == 2*len(x["times"])+1 and x["offsets"][0] == 0
            and np.all(np.diff(x["offsets"]) > 0) and x["offsets"][-1] == len(x["jpeg"]),
            "invalid JPEG boundaries")
    clock = x["clock"]
    require(len(clock) == len(x["touch"]) and np.all(np.diff(clock) > 0), "bad acquisition clock")
    local = t-(t[0]-31)
    dt = clock[local] - clock[local-31]
    evidence = dict(pack_sha256=meta["sha256"], vt_sha256=meta["vt_sha256"],
                    pillow=pillow_version, clock_sha256=array_sha(clock),
                    age31_seconds=np.quantile(dt, [0, .5, 1]).tolist())
    batches = sparse_batches(t, current, x["times"], x["touch"],
                             lambda i: decode_pair(x["jpeg"], x["offsets"], i), batch, workers)
    return x["state"], x["target"], batches, evidence


def build(args):
    import torch
    from tacloop.data import _FrameReader

    torch.set_num_threads(1)
    require(args.decode_workers > 0 and args.batch > 0, "invalid decode workers or batch")
    require(not (args.raw and (args.extra or args.vt)), "choose one raw source per invocation")
    allowed = partitions()
    work = defaultdict(list)
    plans = {}
    for task in args.tasks:
        plan = plans[task] = core.load_plan(args.cache, task)
        for i, part in core.pending(args.cache/task, plan, args.shard):
            check_part(part, allowed)
            work[part["name"]].append((task, i, part))
    if not work:
        return
    require(len({v["sensor_sha256"] for v in plans.values()}) == 1, "different FR3 AE or calibration")
    contracts = {} if args.raw else open_transport(args.tasks, args.extra, args.vt)
    engine = Fr3Encoder(args.cache/args.tasks[0], args.device, args.batch)

    def emit(task, i, part, state, target, batches, evidence):
        from adaptive_sensors import window_indices
        t = core.times(part)
        vi, ti, length = window_indices(t, part["lo"])
        np.testing.assert_array_equal(vi, t[:, None] + FRAMES)
        np.testing.assert_array_equal(ti, t[:, None] + TOUCH)
        require((length == 31).all(), "FR3 needs a full segment history")
        data = core.materialize(part, state, target, batches, engine)
        core.finish(args.cache/task, plans[task], i, data, engine, evidence)

    for name, jobs in work.items():
        if contracts:
            for task, i, part in jobs:
                emit(task, i, part, *sparse_input(task, part, contracts[task], args.batch, args.decode_workers))
            continue
        path = args.raw/(name+".npz")
        signature = archive_signature(path)
        require(all(signature == p["archive"] for _, _, p in jobs), "different raw archive " + name)
        q = vectors(path)
        with ZipFile(path) as archive, archive.open("cams.npy") as v, archive.open("tactile.npy") as p:
            rgb, pads = _FrameReader(v), _FrameReader(p)
            require(rgb.frame_shape == (2, 256, 256, 3) and pads.frame_shape == (2, 224, 128)
                    and rgb.dtype == pads.dtype == np.uint8, "wrong FR3 image data")
            for task, i, part in sorted(jobs, key=lambda x: x[2]["first"]):
                t = core.times(part)
                emit(task, i, part, q["state"][t], q["action"][t[:, None] + np.arange(1, 17)],
                     raw_batches(t, rgb, pads, args.batch), dict(archive=signature))


def main():
    p = core.parser(__doc__)
    p.add_argument("--index", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--extra", type=Path, action="append")
    p.add_argument("--vt", type=Path)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    p.add_argument("--decode-workers", type=int, default=2)
    args = p.parse_args()
    require(len(set(args.tasks)) == len(args.tasks), "repeated task")
    if args.phase == "prepare":
        prepare(args)
    elif args.phase == "build":
        build(args)
    else:
        for task in args.tasks:
            core.reduce_task(args.cache, task, args.phase == "verify")


if __name__ == "__main__":
    main()
