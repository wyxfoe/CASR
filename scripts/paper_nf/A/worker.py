"""Native prediction and the original three-frame checks. No simulator imports."""
from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import numpy as np

from paper_nf.A.contract import (NATIVE_TASK, SEEDS, TICKS, VAL, check_catalog, check_packet,
                                 folder, inputs, key, validate_preflight)
from recog07_freeze_rollout_io import MAX_STEPS, SENSORS, now, publish, sha_array
from tacmind_rollout import CAMERAS, PADS, PREFIX, read, receive, require, send


def load(root, seed):
    import torch
    from safetensors.torch import load_model
    from tacmind_act_worker import Policy

    sys.path.insert(0, str(root / "TacMind"))
    from policy.adapters import act_tactile

    require(Path(act_tactile.__file__).resolve() ==
            (root / "TacMind/policy/adapters/act_tactile.py").resolve(), "wrong adapter import")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    base = folder(root, seed)
    spec = read(base / "manifest.json")

    class Native(Policy):
        # The original load() hardcodes seed 0 and runs its own preflight.
        # Keep the actual predict() unchanged for all three frozen seeds.
        def __init__(self):
            self.api = act_tactile
            self.model = self.api.initialize_model(spec["config"], restoring=True)
            load_model(self.model, str(base / "model.safetensors"), strict=True)
            self.model.eval()
            with np.load(base / "normalization.npz", allow_pickle=False) as z:
                self.stats = dict(z)

    policy = Native()
    m = policy.model
    require(tuple(m.camera_names) == CAMERAS and tuple(m.tactile_names) == PADS and len(m.backbones) == 2
            and m.vectorize_backbones and sum(p.numel() for p in m.parameters()) == spec["params"],
            "native ACT camera, tactile or parameter mismatch")
    return policy


def samples(root):
    from tacloop.datasets.tacmind import TacMindDataset, _h264_rows

    path = root / "hdf5" / NATIVE_TASK / check_catalog(root)[-1]["file"]
    name = f"{NATIVE_TASK}/{VAL}"
    ds = TacMindDataset(path, cam_size=None, split="val", splits=dict(train=[], val=[name], test=[]))
    with ds.open_episode(name) as ep:
        span = slice(0, TICKS[-1] + 1)
        state = ep.proprio(span)
        images = {k: _h264_rows(ep.demo["obs"][k], span) for k in SENSORS}
        return [(t, dict(state=state[t], **{k: v[t].copy() for k, v in images.items()}),
                 ep.action(slice(t, t+16))) for t in TICKS]


def preflight(root, revision, out):
    require(not out.exists() and not out.is_symlink(), "occupied preflight")
    report = dict(started=now(), resets=0, checks=[], passed=False)
    try:
        report["inputs"] = inputs(root, revision)
        frames = samples(root)
        for seed in SEEDS:
            policy = load(root, seed)
            with np.load(folder(root, seed) / "val.npz", allow_pickle=False) as z:
                for t, packet, target in frames:
                    check_packet(packet)
                    ix, = np.flatnonzero((z["ids"] == [VAL, t]).all(axis=1))
                    np.testing.assert_array_equal(z["target"][ix], target)
                    prediction = policy.predict(**packet)
                    err = abs(prediction - z["native"][ix]).max(axis=0)
                    row = dict(seed=seed, t=t, arm_max_rad=float(err[:7].max()), gripper_max=float(err[7]),
                               prediction_sha256=sha_array(prediction))
                    report["checks"].append(row)
                    print("ACT_REPLAY", row, flush=True)
                    require(row["arm_max_rad"] < .003 and row["gripper_max"] < .01, "native ACT mismatch")
            del policy
        report["passed"] = True
        validate_preflight(report, report["inputs"])
    except BaseException as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        publish(out, dict(report, finished=now()))
    print("ACT_PREFLIGHT_OK", out, flush=True)


def serve(args):
    expected = inputs(args.root, args.revision)
    validate_preflight(read(args.preflight), expected)
    seed = scene = tick = policy = None
    seen = set()
    with socket.socket(fileno=args.fd) as sock:
        send(sock, ready=1)
        while True:
            msg = receive(sock)
            if not msg:
                return
            if set(msg) == {"begin"}:
                pair = tuple(msg["begin"].tolist())
                key(*pair)
                require(pair not in seen, "repeated ACT key")
                seen.add(pair)
                if pair[0] != seed:
                    policy = None
                    policy = load(args.root, pair[0])
                seed, scene = pair
                tick = 0
                send(sock, begin=msg["begin"], checkpoint=expected["models"][seed]["checkpoint_sha256"])
                continue
            require(policy is not None and tick < MAX_STEPS and msg.pop("key").tolist() == [seed, scene, tick],
                    "invalid ACT request order")
            check_packet(msg)
            start = time.perf_counter()
            prediction = policy.predict(**msg)
            send(sock, target=prediction, latency_ms=(time.perf_counter()-start)*1000)
            tick += PREFIX
