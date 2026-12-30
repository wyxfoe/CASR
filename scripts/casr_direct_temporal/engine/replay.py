"""Compare cached and online Direct actions at the three signed validation ticks.

The original bank stores the present as row 16 of a raw 17-pair clip.
Current-only replay seeks to those three RGB pairs; neither earlier pixels
nor the 'past' feature array enter that model. The full archive is hashed
by the caller independently from selecting sensor content.
"""
from __future__ import annotations

import struct
import zipfile

import numpy as np
import torch

import adaptive_client as wire
import adaptive_sensors as sensors
from adaptive_plan import require
from adaptive_policy import fields, keyed_noise, physical
from adaptive_timing import PINS, replay
from scripts.casr_st.spec import TASK, config
from scripts.casr_st.replay import difference, selected
from . import MODES


def _current_pairs(path):
    """Read only the three final RGB pairs in the signed uncompressed np.savez format."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("rgb.npy")
        require(archive.namelist().count("rgb.npy") == 1 and info.compress_type == zipfile.ZIP_STORED,
                "current replay requires original uncompressed RGB member")
    with path.open("rb", buffering=0) as f:
        f.seek(info.header_offset)
        header = f.read(30)
        require(header[:4] == b"PK\x03\x04", "invalid local ZIP header")
        name_size, extra_size = struct.unpack_from("<HH", header, 26)
        require(f.read(name_size) == b"rgb.npy", "unexpected replay member")
        f.seek(extra_size, 1)
        start = f.tell()
        require(np.lib.format.read_magic(f) == (1, 0), "unexpected frozen NPY version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        require(shape == (3, 17, 2, 256, 256, 3) and dtype == np.uint8 and not fortran
                and f.tell() - start + int(np.prod(shape)) == info.file_size, "invalid replay RGB layout")
        pair = int(np.prod(shape[2:]))
        frames = []
        for _ in range(shape[0]):
            f.seek(16*pair, 1)
            frames.append(np.frombuffer(f.read(pair), dtype=np.uint8).reshape(shape[2:]))
        return np.stack(frames)


def inputs(path, task, mode):
    require(task == TASK and mode in MODES, "not a Direct validation key")
    if mode == "D_SHORT":
        return replay(path, task)
    episode, ticks = PINS[task]
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"]
        require(ids.dtype == np.int64 and ids.tolist() == [[episode, t] for t in ticks],
                "unrecognized development replay keys")
        arrays = {k: data[k] for k in ("state", "length", "touch")}
    for k, shape, dtype in (("state", (3, 9), np.float32), ("length", (3,), np.int64),
                            ("touch", (3, 32, 2, 28, 16), np.uint8)):
        require(arrays[k].shape == shape and arrays[k].dtype == dtype, "invalid replay "+k)
    require(np.isfinite(arrays["state"]).all() and arrays["length"].tolist() == [min(t, 31) for t in ticks],
            "invalid proprioception or history length")
    # Match pack_history and decoding. Only one RGB pair per tick is transmitted.
    arrays["rgb"] = np.repeat(_current_pairs(path)[:, None], 17, axis=1)
    return [(episode, t, {k: a[i] for k, a in arrays.items()}) for i, t in enumerate(ticks)]


def wire_inputs(tapes, mode):
    sent, received = set(), {}
    packets = []
    for _, _, src in tapes:
        meta, data, sent = wire.encode_packet(src, mode, sent)
        require(meta["input_spec"] == config(mode)
                and len(meta["frames"]) == (1 if mode == "D_CUR" else 17)
                and set(data) == {"state", "length", "rgb", "touch"}, "incorrect packet identity")
        decoded, received = wire.decode_packet(meta, data, mode, received)
        require(set(decoded) == set(src), "packet keys")
        for k in src:
            np.testing.assert_array_equal(decoded[k], src[k])
        packets.append(decoded)
    return {k: np.stack([p[k] for p in packets]) for k in packets[0]}


def check_fields(mode, names):
    expected = {"current", "length", "touch", "instant"}
    if mode == "D_SHORT":
        expected.add("past")
    require(mode in MODES and set(names) == expected, "invalid Direct sensor features")


def check_call(o):
    require({"gf", "f", "a", "gh", "r"}.issubset(o) and not {"gq", "u", "route_q"}.intersection(o),
            "Direct path mismatch")
    require(o["valid"].tolist() == [False, True, True], "incorrect availability mask")
    direct = o["c"] + o["gf"] * o["f"]
    expected = direct + (o["gh"] * o["r"]).masked_fill(~o["valid"][:, None, None], 0)
    require(torch.equal(o["y"], expected), "incorrect direct residual or history masking")


@torch.inference_mode()
def mixed(worker, mode, ids, ref, tapes):
    """Replay the exact same packets used by the singleton and RPC checks."""
    rows = [int(np.flatnonzero((ids == [e, t]).all(1)).item()) for e, t, _ in tapes]
    use = fields(mode)
    check_fields(mode, use)  # before any cache access
    batch = selected(worker.folder, worker.meta, rows, use)
    np.testing.assert_array_equal(batch["ids"], ids[rows])
    received = wire_inputs(tapes, mode)
    np.testing.assert_array_equal(received["state"], batch["state"])
    np.testing.assert_array_equal(received["length"], [0, 4, 31])
    np.testing.assert_array_equal(received["length"], batch["length"])
    data = {k: torch.as_tensor(x, device=worker.device) for k, x in received.items()}
    encoded = sensors.encode(worker.vm, worker.net, worker.rest, worker.scale, data["rgb"],
                             data["touch"], data["length"], mode=mode)
    check_fields(mode, encoded)
    stored = {k: torch.as_tensor(batch[k], device=worker.device) for k in use}
    eps = torch.stack([keyed_noise(TASK, e, t, 0) for e, t, _ in tapes]).to(worker.device)

    def evaluate(features, observer=None):
        return physical(worker.model, worker.norm, features, data["state"], eps, observer).cpu().numpy()

    calls = []

    def observe(o):
        check_call(o)
        calls.append(1)

    raw, cached = evaluate(encoded), evaluate(stored)
    np.testing.assert_array_equal(raw, evaluate(encoded, observe))
    require(len(calls) == 20, "midpoint call count")
    return dict(valid=True, observer_exact=True, calls=len(calls), length=batch["length"].tolist(),
                keys=ids[rows].tolist(), fields=list(use), raw_vs_stored=difference(raw, cached),
                raw_vs_validation=difference(raw, ref[rows]), stored_vs_validation=difference(cached, ref[rows]),
                noise_sha256=wire.fingerprint(eps.cpu().numpy()),
                wire_rgb_count=1 if mode == "D_CUR" else 17, touch_frames=32,
                direct=True, correction=False, replay_sha256=worker.meta["replay_sha256"])
