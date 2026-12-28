"""Read the pinned Recog 07 development recordings and audit causal packets."""
from __future__ import annotations

import numpy as np
import torch

import adaptive_sensors as sensors
import recog07_freeze_train_data as native
from recog07_freeze_common import require
from recog07_freeze_train_data import PROBE, TICKS, array_sha, sha


TASK = "recog07"


def sources(root, tok):
    """Use only the original catalogue, encoder identities and calibration.

    native.legacy verifies the baseline source bytes. No historical visual or
    tactile window is used as an input to the new cache.
    """
    table, rows = native.catalog(root)
    spec = native.legacy(root, rows)
    require(table["max_steps"] == 552 and spec["spec"] == table["spec"]
            and rows[80]["seed"] == PROBE and sha(tok) == spec["ae"], "Recog source identity")
    ae = torch.load(tok, map_location="cpu", weights_only=True)
    require(ae["no_vq"] is True and ae["window"] == 32, "expected continuous 32-frame AE")
    with np.load(root / "cache_v1" / native.TASK / "sensor.npz", allow_pickle=False) as a:
        sensor = dict(enc=ae["enc"], vq=ae["vq"], rest=torch.from_numpy(a["rest"]),
                      scale=float(a["scale"]))
    return table, rows, spec, sensor


def audit_calibration(pads, sensor):
    """Reproduce tacmind_features.extract in catalogue order, including final frames."""
    require(pads.dtype == np.uint8 and pads.shape == (len(pads), 2, 28, 16),
            "invalid training calibration frames")
    train = pads.astype(np.float32) / 255
    rest = train.mean(0, dtype=np.float64).astype(np.float32)
    scale = max(float((train - rest).std()), 1e-5)
    np.testing.assert_array_equal(rest, sensor["rest"].numpy())
    require(scale == sensor["scale"], "train-only scale mismatch")
    return dict(frames=len(train), pads_sha256=array_sha(pads), rest_sha256=array_sha(rest), scale=scale)


def indices(n):
    ticks = np.arange(n, dtype=np.int64)
    vi, ti, length = sensors.window_indices(ticks)
    np.testing.assert_array_equal(vi[:, :-1], np.maximum(ticks[:, None] - np.arange(31, 0, -2), 0))
    np.testing.assert_array_equal(vi[:, -1], ticks)
    np.testing.assert_array_equal(ti, np.maximum(ticks[:, None] - np.arange(31, -1, -1), 0))
    np.testing.assert_array_equal(length, np.minimum(ticks, 31))
    return vi, ti, length


def ids(row):
    return np.column_stack((np.full(row["count"], row["seed"], dtype=np.int64),
                            np.arange(row["count"], dtype=np.int64)))


def read_episode(root, row, spec, *, replay_only=False):
    """A verified one-file dataset never enumerates or opens any other payload."""
    n, count = row["frames"], row["count"]
    require(not replay_only or row["seed"] == PROBE, "wrong probe episode")
    with native.recording(root, row) as ep:
        q, target = native.labels(ep)
        np.testing.assert_array_equal(q, ep.demo["obs/joint_pos"][:count].astype(np.float32))
        u = ep.demo["actions"][:].astype(np.float32)
        u[:, :7] = u[:, :7] * np.asarray(spec["arm_scale"], np.float32) + np.asarray(spec["arm_offset"], np.float32)
        require(np.max(np.abs(u[:, 7])) <= 1.00001, "invalid continuous gripper command")
        np.testing.assert_array_equal(target, np.lib.stride_tricks.sliding_window_view(u, 16, axis=0).transpose(0, 2, 1))
        clock = ep.demo["obs/gsmini_contact_time"][:]
        require(clock.shape == (n, 5) and np.allclose(np.diff(clock.ravel()), .01, atol=1e-9, rtol=0),
                "inconsistent 100 Hz substeps at 20 Hz control")
        stop = max(TICKS) + 1 if replay_only else count
        rgb = native.sensors(ep, native.CAMERAS, 0, stop)
        # Calibration uses the full train stream. Only decision rows go into the network.
        pads = native.sensors(ep, native.TACTILE, 0, n if row["split"] == "train" else stop)
    require(rgb.shape == (stop, 2, 256, 256, 3) and pads.shape[1:] == (2, 28, 16)
            and rgb.dtype == pads.dtype == np.uint8, "invalid preprocessed streams")
    return q, target, rgb, pads


def replay_inputs(q, rgb, pads):
    vi, ti, length = indices(len(q))
    packets = []
    for t in TICKS:
        obs = [(q[i], rgb[i], pads[i]) for i in range(max(t-31, 0), t+1)]
        pkt = sensors.pack_history(obs)
        for actual, expected in ((pkt["state"], q[t]), (pkt["rgb"], rgb[vi[t]]),
                                 (pkt["touch"], pads[ti[t]]), (pkt["length"], length[t])):
            np.testing.assert_array_equal(actual, expected)
        packets.append(pkt)
    return dict(ids=np.array([[PROBE, t] for t in TICKS], dtype=np.int64),
                **{k: np.stack([p[k] for p in packets]) for k in packets[0]})


def check_reference(tok, net, rest, scale, packets):
    """Exact same-device Z and E checks against the original continuous path."""
    from tacmind_features import calibrate, tactile_tokens
    from train_policy import FrozenTactileTokenizer

    ae = FrozenTactileTokenizer(torch.load(tok, map_location="cpu", weights_only=True)).to(rest.device)
    # The legacy calibrator runs NumPy validation before copying to ae.rest.
    # Keep the device tensor untouched for the adaptive path below.
    calibrate(ae, rest.detach().cpu().numpy(), scale)
    pads = torch.as_tensor(packets["touch"], device=rest.device)
    spatial = []
    handle = ae.enc.register_forward_hook(lambda m, args, output: spatial.append(output))
    try:
        z = tactile_tokens(ae, pads.flatten(0, 1), np.arange(len(pads)*32).reshape(-1, 32))
    finally:
        handle.remove()
    actual, instant = sensors.tactile_tokens(net, rest, scale, pads)
    require(len(spatial) == 1 and torch.equal(z, actual)
            and torch.equal(instant, spatial[0][:, -1].reshape(len(pads), 2, 64).half()),
            "same-input continuous token or instantaneous feature mismatch")
    return dict(exact=True, touch=array_sha(z.cpu().numpy()), instant=array_sha(instant.cpu().numpy()))


def check_replay(vm, net, rest, scale, packets, arrays):
    """Fresh singleton worker calls versus the cached extraction batch on the same GPU."""
    comparisons = []
    for i, t in enumerate(TICKS):
        np.testing.assert_array_equal(arrays["ids"][t], packets["ids"][i])
        np.testing.assert_array_equal(arrays["state"][t], packets["state"][i])
        args = [torch.as_tensor(packets[k][i:i+1], device=rest.device) for k in ("rgb", "touch", "length")]
        fresh = sensors.encode(vm, net, rest, scale, *args)
        require(fresh["length"].item() == arrays["length"][t], "wrong replay history")
        errors = {}
        for key in ("current", "past", "touch", "instant"):
            pred = fresh[key][0].cpu().numpy().astype(np.float64)
            ref = arrays[key][t].astype(np.float64)
            limit = .05 if key in ("current", "past") else .005
            if key == "past" and t == 0:
                require(not np.any(ref) and not np.any(pred), "past at first observation")
                rel = 0.
            else:
                norm = np.linalg.norm(ref)
                require(norm > 0, "empty feature " + key)
                rel = float(np.linalg.norm(pred - ref) / norm)
            require(rel <= limit, f"probe {t} {key} relative L2 {rel} exceeds {limit}")
            errors[key] = dict(rel_l2=rel, limit=limit, max_abs=float(np.max(np.abs(pred - ref))))
        comparisons.append(dict(t=t, errors=errors))
    return comparisons


def audit(root, tok):
    """CPU-only read-only catalogue, labels, sample alignment and AE preflight."""
    table, rows, spec, sensor = sources(root, tok)
    net, rest, scale = sensors.load_sensor(sensor, "cpu")
    q, target, rgb, pads = read_episode(root, rows[80], table["spec"], replay_only=True)
    packets = replay_inputs(q, rgb, pads)
    original = check_reference(tok, net, rest, scale, packets)
    return dict(task=TASK, split_sha256=native.SPLIT, train=native.NTRAIN, val=native.NVAL,
                ntrain_episodes=80, nval_episodes=10, ae=spec["ae"], jepa=spec["jepa"],
                calibration=spec["files"]["sensor.npz"], rest=array_sha(rest.numpy()), scale=scale,
                probe=PROBE, ticks=TICKS, labels=array_sha(target), reference=original,
                replay={k: array_sha(x) for k, x in packets.items()})
