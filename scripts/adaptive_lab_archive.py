"""UniVTAC clean51 development keys, sensor contract and lossless episode I/O."""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np

from tacmind_rollout import checksum, require
from univtac_data import CAMERAS, EXEC, H, SEEDS, TACTILE, sensors

TASK = "univtac_grasp_classify"
MODES = ("V", "D", "Full", "NF")
LIMIT = 300
HZ = 60
CHANNELS = CAMERAS + TACTILE
GOALS = {"rough": "orange", "plain": "green"}
LABELS = dict(zip(SEEDS, ("rough", "rough", "plain", "rough", "plain"), strict=True))
PACKED = ("state", "rgb", "touch", "length")


def key(job):
    """Restrict dispatch to the 60 frozen development keys before opening a client."""
    mode, seed, scene = job["mode"], job["seed"], job["scene"]
    require(job.get("task", TASK) == TASK and mode in MODES and
            type(seed) is int and seed in (0, 1, 2) and type(scene) is int and scene in SEEDS,
            "outside UniVTAC development matrix")
    return dict(task=TASK, mode=mode, seed=seed, scene=scene)


def identity(job, reply):
    expected = key(job)
    require(key(reply) == expected and reply["task"] == TASK, "wrong policy identity")
    sha, revision = reply["checkpoint_sha256"], reply["revision"]
    require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha) and
            isinstance(revision, str) and revision.strip(), "invalid worker receipt")
    require(job.get("checkpoint_sha256", sha) == sha and job.get("revision", revision) == revision,
            "dispatch and worker disagree")
    return dict(**expected, checkpoint_sha256=sha, revision=revision)


def publish(path, obj):
    """Atomic, exclusive publication, even if another process already sealed this path."""
    tmp = path.with_name("." + path.name + ".part")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()


def hashes(folder, names):
    return {name: checksum(folder / name) for name in names}


def s3_state(q):
    """Original S3 sim_state on the first finger, in metres before conversion."""
    state = np.array(q, dtype=np.float32, copy=True)
    require(state.shape == (8,) and np.isfinite(state).all(), "bad S3 state")
    # NumPy 2 changed promotion for scalar arithmetic. Pin the original S3
    # float64 intermediate before the single assignment back to float32.
    state[7] = np.clip(float(state[7]) / .04, 0., 1.)
    return state


def inputs(q, frames):
    state, images, pads = sensors(q, frames[:2], frames[2:])
    return s3_state(state), images, pads


def indices(t):
    require(type(t) is int and 0 <= t < LIMIT and t % EXEC == 0, "wrong decision tick")
    # Recorded state zero is the first measured boundary after pre_move.
    touch = np.maximum(0, t + np.arange(-31, 1, dtype=np.int64))
    return np.r_[touch[::2], t], touch


def fingerprint(packet):
    return np.array([hashlib.sha256(np.asarray(packet[k]).tobytes()).hexdigest()
                     for k in PACKED], dtype="S64")


def checked_packet(history, t, pack_history):
    """Verify the shared packer against actual available boundaries, including left padding."""
    require(len(history) == min(t + 1, 32), "missing boundary or synthetic history")
    packed = pack_history(list(history))
    require(set(packed) == set(PACKED), "unexpected worker input fields")
    rgb_idx, touch_idx = indices(t)
    start = t + 1 - len(history)
    reference = dict(state=history[-1][0], length=np.int64(min(t, 31)),
                     rgb=np.stack([history[i - start][1] for i in rgb_idx]),
                     touch=np.stack([history[i - start][2] for i in touch_idx]))
    for k, ref in reference.items():
        x = np.asarray(packed[k])
        require(x.dtype == ref.dtype and np.array_equal(x, ref), "misaligned " + k)
    return packed, dict(t=t, length=reference["length"], rgb_idx=rgb_idx, touch_idx=touch_idx,
                        state=reference["state"], input_sha256=fingerprint(packed))


def prediction(reply):
    result = {}
    for name, shape in (("target", (H, 8)), ("noise", (H, 8)), ("gates", (20, H, 3))):
        x = np.asarray(reply[name])
        require(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(),
                "invalid policy " + name)
        if name == "gates":
            require(np.all((x == -1) | ((x >= 0) & (x <= 1))), "invalid gate value")
        result["predicted" if name == "target" else name] = x.copy()
    latency = float(reply["latency_ms"])
    require(np.isfinite(latency) and latency >= 0, "invalid worker latency")
    return dict(**result, compute_ms=latency)


def stacked(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def save_trace(folder, states, commands, plans):
    n = len(commands)
    require(len(states) == n + 1 and 0 < n <= LIMIT, "invalid trajectory length")
    z = dict(**stacked(states), **stacked(plans), target=np.stack(commands),
             time=np.arange(n + 1) / HZ)
    np.testing.assert_array_equal(z["t"], np.arange(0, n, EXEC))
    np.testing.assert_array_equal(z["target"], z["predicted"][:, :EXEC].reshape(-1, 8)[:n])
    np.testing.assert_array_equal(np.diff(z["physical"]), np.full(n, 2))
    with (folder / "trajectory.npz").open("xb") as f:
        np.savez_compressed(f, **z)
