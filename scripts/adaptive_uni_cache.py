"""Clean51 Grasp Classify cache. Use prepare, one build per assigned rank, then reduce.

prepare --cache C --root U --ae tactile_ae_v3.pt --shards 1
build   --cache C --root U --shard 0 --device cuda:0 --batch 16
reduce  --cache C
verify  --cache C
U contains data/isaac51/grasp_classify/{verified_16.json,metadata.json,hdf5/}.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import adaptive_fr3_cache_core as core
from adaptive_fr3_cache_core import UNI, REPLAY, require, sha
from adaptive_fr3_cache_source import array_sha
from univtac_data import CAMERAS, DATA, H, TACTILE, aligned, episode, protocol

# unidev01 S3 cache in its original order. Do not reuse the mixed video features.
VERIFIED = "740728b44c1ba04361aa04dc4a03f17ed1c970be63d9ba9dcdc68dfaddaa7648"
NUMERIC = ("c796c96b58c285d81497a4b2842813b91aa7f9a8e7f7217f8407ac92d35297a7",
           "1bdf2453e6ab475fe638a212181096f1969deb47064dbc825e85d2cb0b82434a",
           "512d8b3e1da583d7e9f1755ba31fd18978f7d13bd8536846247bc88119fa3357")
REST_SHA = "9760bd1f2f388ae32dee8826e3fecb20e9d7064df5cb06c963f157b92be72363"
SCALE = 0.027543051168322563


def native(root):
    import cv2
    cv2.setNumThreads(1)
    require(root is not None and sha(root/"data/isaac51/grasp_classify/verified_16.json") == VERIFIED,
            "expected the original clean51 manifest")
    spec = protocol(root)
    require(spec["val"] == ["episode_083", "episode_013"] and all(
        spec["files"][k]["seed"] == int(k[-3:]) for k in spec["train"] + spec["val"]),
        "unexpected clean51 episode IDs")
    return spec


def state_s3(q):
    """Match the historical sim_state scalar division under NumPy 1.x exactly."""
    x = np.array(q, dtype=np.float32, copy=True)
    require(x.shape[-1] == 8 and np.isfinite(x).all(), "bad current q")
    x[..., 7] = np.clip(x[..., 7].astype(np.float64) / .04, 0., 1.)
    return x


def windows(q):
    raw, next_q = aligned(q)
    # The label path divides a float32 array in-place, with no command clip.
    next_q[:, 7] /= .04
    t = np.arange(len(q)-H)
    return state_s3(raw[:len(t)]), next_q[t[:, None] + np.arange(H)]


def calibration(pads):
    x = np.concatenate(pads).astype("f") / 255
    rest = x.mean(0, dtype="d").astype("f")
    scale = max(float((x-rest).std()), 1e-5)
    return rest, scale


def prepare(args):
    import cv2
    spec = native(args.root)
    parts, pads, raw_numeric = [], [], []
    require(1 <= args.shards <= 18, "bad shard count")
    for split in ("train", "val"):
        for name in spec[split]:
            row = spec["files"][name]
            q, _, pad = episode(args.root, row)
            if split == "train":
                pads.append(pad)
            state, label = windows(q)
            n = len(state)
            ids = np.column_stack([np.full(n, row["seed"]), np.arange(n)]).astype("i8")
            raw_numeric.append((ids, state, label))
            parts.append(dict(name=name, episode=row["seed"], split=split, lo=0, hi=len(q),
                              first=0, stride=1, n=n, rank=len(parts) % args.shards,
                              source_sha256=row["sha256"], pad_sha256=array_sha(pad)))
    require(tuple(array_sha(np.concatenate(x)) for x in zip(*raw_numeric)) == NUMERIC,
            "S3 states, IDs or labels differ")
    rest, scale = calibration(pads)
    require(array_sha(rest) == REST_SHA and abs(scale-SCALE) <= 2e-8, "native train calibration differs")
    info = dict(data=DATA, manifest_sha256=VERIFIED, cameras=list(CAMERAS), fingers=list(TACTILE),
                hz=60, physics_hz=120, history_max_seconds=31/60, history_min_seconds=1/60,
                state="q[t,:8], first finger in m / .04 clipped to [0,1] as in S3",
                target="measured q[t+1:t+17,:8], first finger in m / .04, no clipping",
                calibration="all frames, 16 train episodes only", calibration_frames=sum(map(len, pads)),
                image_processing="native univtac_data.sensors, INTER_AREA and RGB2GRAY for pads",
                cv2=cv2.__version__, pad_units="uint8", replay_ids=[[83, t] for t in REPLAY])
    # Use the verified reference scalar to avoid variability of float32 std
    # reductions between NumPy CPU implementations.
    core.prepare(args.cache, UNI, parts, {s: spec[s] for s in ("train", "val")},
                 core.sensor(args.ae, (rest, SCALE)), info, args.shards, NUMERIC)


def pack_at(state, rgb, pads, t, pack):
    history = [(state[k], rgb[k], pads[k]) for k in range(max(0, t-31), t+1)]
    x = pack(history)
    np.testing.assert_array_equal(x["state"], state[t])
    require(x["length"] == min(t, 31), "wrong history length")
    return x


def batches(state, rgb, pads, batch, pack, pinned):
    pos = 0
    while pos < len(state):
        # The three deployment probes use batch one for both passes.
        stop = min(pos+batch, len(state))
        if pinned:
            stop = pos+1 if pos in REPLAY else min([stop] + [i for i in REPLAY if i > pos])
        rows = [pack_at(state, rgb, pads, i, pack) for i in range(pos, stop)]
        yield tuple(np.stack([r[k] for r in rows]) for k in ("rgb", "touch", "length"))
        pos = stop


def replay_inputs(data, rgb, pads, engine):
    """Independent direct indices and a fresh singleton encoding, without pack_history."""
    t = np.array(REPLAY, dtype=np.int64)
    raw = dict(ids=data["ids"][t], state=data["state"][t], length=t,
               rgb=rgb[np.maximum(t[:, None]+np.r_[np.arange(-31, 0, 2), 0], 0)],
               touch=pads[np.maximum(t[:, None]+np.arange(-31, 1), 0)])
    for j, i in enumerate(REPLAY):
        out = engine(*(raw[k][j:j+1] for k in ("rgb", "touch", "length")))
        for key in ("current", "past", "touch", "instant", "length"):
            np.testing.assert_array_equal(out[key][0], data[key][i], err_msg="replay " + key)
    return raw


def build(args):
    import cv2
    from adaptive_sensors import pack_history

    spec = native(args.root)
    folder = args.cache/UNI
    plan = core.load_plan(args.cache, UNI)
    require(plan["metadata"]["cv2"] == cv2.__version__, "different OpenCV versions")
    todo = list(core.pending(folder, plan, args.shard))
    if not todo:
        return
    engine = core.Encoder(folder, args.device, args.batch)
    for i, part in todo:
        row = spec["files"][part["name"]]
        require(row["sha256"] == part["source_sha256"], "changed raw source")
        q, rgb, pad = episode(args.root, row)
        require(array_sha(pad) == part["pad_sha256"], "pad decoding changed")
        state, target = windows(q)
        pinned = part["episode"] == 83
        data = core.materialize(part, state, target,
                                batches(state, rgb, pad, args.batch, pack_history, pinned), engine)
        replay = replay_inputs(data, rgb, pad, engine) if pinned else None
        evidence = dict(raw_sha256=row["sha256"], rgb_sha256=array_sha(rgb),
                        pad_sha256=array_sha(pad), singleton_replay_exact=list(REPLAY) if pinned else [])
        core.finish(folder, plan, i, data, engine, evidence, replay)


def main():
    p = core.parser(__doc__)
    p.add_argument("--root", type=Path)
    args = p.parse_args()
    if args.phase == "prepare":
        prepare(args)
    elif args.phase == "build":
        build(args)
    else:
        core.reduce_task(args.cache, UNI, args.phase == "verify")


if __name__ == "__main__":
    main()
