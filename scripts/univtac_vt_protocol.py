"""Strict per-episode VT request binding and lossless evidence, usable without torch or Isaac."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from tacmind_rollout import checksum, require
from uni_eval_protocol import binary
from univtac_data import EXEC, SEEDS, TASK
from univtac_vt_data import ARMS, RECIPE, executed, fingerprint, physical, start

CASES = {f"{scene}_{arm}_tactile": (scene, arm)
         for i, scene in enumerate(SEEDS) for arm in (ARMS if i % 2 == 0 else ARMS[::-1])}


def cases_for(names):
    cases = list(CASES) if names == ["all"] else names
    require(cases and len(set(cases)) == len(cases) and all(k in CASES for k in cases),
            "expected unique development cases")
    return cases


def implementations():
    files = ("univtac_vt_data", "train_univtac_vt", "univtac_vt_protocol", "eval_univtac_vt",
             "univtac_vt_worker", "eval_fm_boundary", "univtac_data", "uni_eval_protocol",
             "train_rgb_baseline", "casr_stdio", "openvitac_transfer", "vt_baselines/common",
             "vt_baselines/models", "vt_baselines/training")
    return {f: checksum(Path(__file__).parent / (f + ".py")) for f in files}


def peer(archive, cases):
    return dict(archive=binary(archive), source=binary(fingerprint(implementations())),
                contract=binary(fingerprint(dict(cases=cases, recipe=RECIPE, task=TASK))))


def indices(arm, t):
    return [max(0, t-1), t] if start(arm) else [t]


def seed_for(scene, t):
    # Same stream as train_rgb_baseline.sample_seed, independent of call order.
    return int.from_bytes(hashlib.sha256(f"0/{TASK}/{scene}/{t}/rgb_dev".encode()).digest()[:4], "little")


def key(case, t):
    scene, arm = CASES[case]
    require(0 <= t < 300 and t % EXEC == 0, "invalid command index")
    return np.array([ARMS.index(arm), scene, t], dtype="<i8")


def sha_array(a):
    return binary(hashlib.sha256(np.ascontiguousarray(a)).hexdigest())


def check_packet(d, case, t):
    require(set(d) == {"key", "raw", "images"}, "only proprioception, cameras and routing allowed")
    raw, images = d["raw"], d["images"]
    n = start(CASES[case][1]) + 1
    require(d["key"].dtype == np.int64 and np.array_equal(d["key"], key(case, t))
            and raw.shape == (n, 8) and raw.dtype == np.float32 and np.isfinite(raw).all()
            and images.shape == (n, 4, 256, 256, 3) and images.dtype == np.uint8, "bad VT request")
    if t == 0 and n == 2:
        require(np.array_equal(raw[0], raw[1]) and np.array_equal(images[0], images[1]), "DP reset padding")


def lookup(images, observed):
    """Compress actual post-normalization encoder inputs by the corresponding uint8 values.

    There are at most 256 values per channel. Unused table entries are zero.
    Require bit-exact round-trip before transport. No calibration input or second forward.
    """
    pixels = np.moveaxis(images, -1, 2)
    require(observed.shape == pixels.shape and observed.dtype == np.float32 and np.isfinite(observed).all(),
            "missing encoder observation")
    lut = np.zeros((*pixels.shape[:3], 256), np.float32)
    for i in np.ndindex(pixels.shape[:3]):
        lut[i][pixels[i]] = observed[i]
    np.testing.assert_array_equal(unpack(images, lut), observed)
    return lut


def unpack(images, lut):
    require(lut.shape == (len(images), 4, 3, 256) and lut.dtype == np.float32, "invalid table")
    pixels = np.moveaxis(images, -1, 2)
    return np.take_along_axis(lut[..., None, :], pixels, axis=-1)


def check_reply(d, r, case, t, weight):
    """Bind the echo, raw packet, exact normalized arrays and 16-step prediction before execution."""
    check_packet(d, case, t)
    scene, arm = CASES[case]
    require(set(r) == {"key", "weight", "raw_sha", "images_sha", "lut", "normalized_sha",
                       "normalized_state", "features_var", "block", "compute_ms", "rng"},
            "wrong response layout")
    for k, expected in (("key", d["key"]), ("weight", binary(weight)),
                        ("raw_sha", sha_array(d["raw"])), ("images_sha", sha_array(d["images"]))):
        np.testing.assert_array_equal(r[k], expected)
    state, fv = r["normalized_state"], r["features_var"]
    require(state.shape == d["raw"].shape and np.isfinite(state).all()
            and fv.shape == d["images"].shape[:2] and np.isfinite(fv).all()
            and np.isfinite(r["compute_ms"]) and float(r["compute_ms"]) > 0 and
            int(r["rng"]) == seed_for(scene, t) and r["block"].shape == (16, 8), "bad forward evidence")
    normalized = unpack(d["images"], r["lut"])
    np.testing.assert_array_equal(sha_array(normalized), r["normalized_sha"])
    y = physical(r["block"])
    return y, executed(y, arm), normalized[:, 2:]
