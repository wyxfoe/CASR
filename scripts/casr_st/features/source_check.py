"""CPU-only check of continuous validation video and sealed NF requests.

Run `python -m scripts.casr_st.features.source_check --help` from the repo root.
Only digests and frame indices are printed. Both windows are checked on the
validation recording. The issued NF requests use Long.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from scripts import adaptive_client as wire
from scripts.adaptive_audit.core import Evidence, matches
from scripts.adaptive_plan import read, require, sha
from . import window_indices
from .cache_plan import array_sha, reference_windows, short_plan

CAMERAS = ("agentview", "wristview")
FINGERS = ("gsmini_left", "gsmini_right")
CHECK_TICKS = (0, 1, 4, 15, 16, 30, 31, 32, 52)
INDEX = Path(__file__).resolve().parents[3] / "docs/results/adaptive_20261229_013742/data/archive_index.csv"


def _preprocess(streams, cameras):
    import cv2

    def convert(frame):
        if cameras:
            return cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (16, 28), interpolation=cv2.INTER_AREA)

    return np.stack([np.stack([convert(x) for x in stream]) for stream in streams], axis=1)


class _Buffer(BytesIO):
    """Exercise the native framing and NPZ codec entirely in memory."""
    sendall = BytesIO.write
    recv_into = BytesIO.readinto


def _wire_check(packet, parent, prior):
    sent, received = prior
    meta, arrays, sent = wire.encode_packet(packet, parent, sent)
    with _Buffer() as stream:
        wire.write(stream, meta, **arrays)
        stream.seek(0)
        meta, arrays = wire.read(stream)
    require(meta["frames"] == [array_sha(x) for x in packet["rgb"]], "wrong camera order")
    decoded, received = wire.decode_packet(meta, arrays, parent, received)
    names = set(packet) - ({"touch"} if parent == "V" else set())
    require(set(decoded) == names and all(
        np.asarray(decoded[k]).dtype == np.asarray(packet[k]).dtype
        and np.array_equal(decoded[k], packet[k]) for k in names), "wire packet mismatch")
    return sent, received


def _packets(state, rgb, pads, ticks, sampling, parents, requests=None):
    # The sender sees at most the last 32 rows. The oracle sees the full
    # recording and uses sliding buffers, independent of the callable under test.
    source, touch, length = reference_windows(len(state))
    prior = {mode: (set(), {}) for mode in parents}
    for t in ticks:
        base = max(t - 31, 0)
        vi, ti, count = window_indices(t - base, visual_sampling=sampling)
        vi, ti = vi + base, ti + base
        require(np.array_equal(vi, source[sampling][t]) and np.array_equal(ti, touch[t])
                and count == length[t], f"wrong {sampling} frame selection at {t}")
        packet = dict(state=state[t], rgb=rgb[vi], touch=pads[ti], length=count)
        for mode in parents:
            prior[mode] = _wire_check(packet, mode, prior[mode])
        hashes = {k: array_sha(v) for k, v in packet.items()}
        if requests is not None:
            matches(requests[t // 4], dict(t=t, mode="NF", length=int(count), uses_touch=True,
                    rgb_indices=vi.tolist(), current_indices=[t] * 4, touch_indices=ti.tolist(),
                    history_source_indices=vi[:-1].tolist(), input_sha256=hashes), f"request {t}")
        yield packet, dict(t=t, rgb_indices=vi.tolist(), touch_indices=ti.tolist(),
                           length=int(count), input_sha256=hashes)


def _check_replay(path, expected):
    with np.load(path, allow_pickle=False) as stored:
        for k, x in expected.items():
            y = stored[k]
            require(x.dtype == y.dtype and x.shape == y.shape and array_sha(x) == array_sha(y),
                    f"wrong Short replay {k}")
    return sha(path)


def validation(root, long_folder, short_replay=None):
    from tacloop.datasets.tacmind import TacMindDataset

    plan = short_plan(long_folder)
    probe = plan["rows"][80]
    episode = plan["replay_episode"]
    name = f"recog/07/{episode}"
    path = root / "hdf5/recog/07/episodes" / f"recog7_seed{episode}.hdf5"
    require(probe["episode"] == episode and probe["split"] == "val"
            and not path.is_symlink() and sha(path) == probe["source_sha256"], "wrong validation source")
    dataset = TacMindDataset(path, cam_size=None, split="val", splits=dict(train=[], val=[name], test=[]))
    span = slice(0, probe["n"])
    with dataset.open_episode(name) as ep:
        state = ep.proprio(span)
        target = ep.action(slice(0, span.stop + 15))[np.arange(span.stop)[:, None] + np.arange(16)]
        rgb = _preprocess(ep.cams(span), True)
        pads = _preprocess(ep.tactile(span), False)
    source = {k: array_sha(x) for k, x in dict(state=state, target=target, rgb=rgb, pads=pads).items()}
    matches(probe, source, "validation source")
    result = dict(episode=episode, rows=span.stop, source=source)
    ticks = plan["replay_ticks"]
    for sampling, parents in (("long", ("V", "D", "NF")), ("short", ("V", "NF"))):
        records, selected = [], []
        for packet, row in _packets(state, rgb, pads, CHECK_TICKS, sampling, parents):
            records.append(row)
            if row["t"] in ticks:
                selected.append(packet)
        replay = dict(ids=np.array([[episode, t] for t in ticks], dtype=np.int64),
                      **{k: np.stack([p[k] for p in selected]) for k in selected[0]})
        raw = BytesIO()
        np.savez(raw, **replay)
        digest = sha256(raw.getbuffer()).hexdigest()
        result[sampling] = dict(rows=records, parents=parents, reconstructed_npz_sha256=digest,
                                fields={k: array_sha(x) for k, x in replay.items()})
        if sampling == "long":
            require(digest == read(long_folder / "complete.json")["replay_sha256"],
                    "reconstructed Long replay does not match the cache receipt")
        elif short_replay is not None:
            result["short"]["checked_file_sha256"] = _check_replay(short_replay, replay)
    return result


def issued(folder):
    """Reconstruct every issued packet of a pinned NF s1 case from raw pixels."""
    ev = Evidence(folder.resolve())
    receipt = ev.seal("sha256")
    scene = receipt["scene"]
    require(scene in (9104, 9106), "expected a registered NF example")
    with INDEX.open(newline="") as f:
        entry, = (r for r in csv.DictReader(f) if (r["task"], r["mode"], r["seed"], r["scene"])
                  == ("recog07", "NF", "1", str(scene)))
    require(ev.checked["completed.json"] == entry["receipt_sha256"], "wrong NF receipt")
    n = int(entry["steps"])
    frames, requests = ev.json("frames.json"), ev.json("requests.json")
    require(len(frames) == n + 1 and len(requests) == len(range(0, n, 4)), "incomplete episode")
    state = ev.arrays("trajectory.npz")["joints"][:n]

    def stream(key):
        path = f"raw/{key}.rgb"
        ev.record(path, sha(ev.path(path)))
        shape = (448, 448, 3) if key in CAMERAS else (240, 320, 3)
        pixels = np.memmap(ev.path(path), mode="r", dtype=np.uint8, shape=(n + 1, *shape))
        require(all(row["t"] == i and row["sha256"][key] == array_sha(pixels[i])
                    for i, row in enumerate(frames)), f"bad {key} frame")
        return pixels[:n]

    rgb = _preprocess(map(stream, CAMERAS), True)
    pads = _preprocess(map(stream, FINGERS), False)
    rows = [row for _, row in _packets(state, rgb, pads, range(0, n, 4), "long", ("NF",), requests)]
    return dict(scene=scene, seed=1, mode="NF", archive_receipt=entry["receipt_sha256"],
                frames=len(frames), requests=len(rows), example=rows[52 // 4])


if __name__ == "__main__":
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="native data root containing hdf5/")
    parser.add_argument("--long", required=True, type=Path, help="sealed Long cache/recog07 directory")
    parser.add_argument("--short-replay", type=Path, help="optional Short replay.npz for byte comparison")
    parser.add_argument("--issued", type=Path, nargs="+", help="NF_s1/{9104,9106}/rawscene directories")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = dict(validation=validation(args.root, args.long, args.short_replay),
                  issued_long=[issued(path) for path in args.issued or []])
    print(json.dumps(report, sort_keys=True, indent=2))
