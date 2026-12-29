"""Matched raw, transport and cached validation replay on the three original non-test ticks."""
import numpy as np
import torch

import adaptive_client as wire
import adaptive_sensors as sensors
from adaptive_plan import require, sha
from adaptive_policy import fields, keyed_noise, physical
from adaptive_timing import replay
from scripts.table3.spec import TASK, current_only, parent


def selected(folder, meta, rows, names):
    result = {}
    start = 0
    for part in meta["shards"]:
        if part["split"] != "val":
            continue
        end = start+part["n"]
        required = [(i, j-start) for i, j in enumerate(rows) if start <= j < end]
        if required:
            f = folder/part["file"]
            require(sha(f) == part["sha256"], "validation sensor cache changed")
            with np.load(f, allow_pickle=False) as data:
                for key in (*names, "state", "ids"):
                    x = data[key]
                    for i, j in required:
                        result.setdefault(i, {})[key] = x[j]
        start = end
    require(len(result) == len(rows) and start == 2318, "missing held-in validation rows")
    return {name: np.stack([result[i][name] for i in range(len(rows))]) for name in (*names, "state", "ids")}


def wire_inputs(tapes, mode):
    sent, received = set(), {}
    packets = []
    for _, _, src in tapes:
        meta, data, sent = wire.encode_packet(src, mode, sent)
        require(len(meta["frames"]) == (1 if current_only(mode) else 17)
                and ("touch" in data) == (parent(mode) == "NF"), "wrong wire fields")
        decoded, received = wire.decode_packet(meta, data, mode, received)
        desired = np.repeat(src["rgb"][-1:], 17, axis=0) if current_only(mode) else src["rgb"]
        np.testing.assert_array_equal(decoded["rgb"], desired)
        for k in ("state", "length", "touch"):
            if k in decoded:
                np.testing.assert_array_equal(decoded[k], src[k])
        packets.append(decoded)
    return {k: np.stack([p[k] for p in packets]) for k in packets[0]}


def difference(a, b):
    delta = abs(a-b)
    require(delta.shape == (3, 16, 8) and np.isfinite(delta).all()
            and delta[:, :, :7].max() <= .005 and delta[:, :, 7].max() <= .05, "raw/cache action mismatch")
    return dict(arm_max_rad=float(delta[:, :, :7].max()), grip_max=float(delta[:, :, 7].max()))


@torch.inference_mode()
def mixed(worker, mode, ids, ref):
    tapes = replay(worker.folder/"replay.npz", TASK)
    rows = [int(np.flatnonzero((ids == [e, t]).all(1)).item()) for e, t, _ in tapes]
    use = fields(mode)
    batch = selected(worker.folder, worker.meta, rows, use)
    np.testing.assert_array_equal(batch["ids"], ids[rows])
    received = wire_inputs(tapes, mode)
    np.testing.assert_array_equal(received["state"], batch["state"])
    np.testing.assert_array_equal(received["length"], [0, 4, 31])
    to_device = lambda v: torch.as_tensor(v, device=worker.device)
    current = {k: to_device(x) for k, x in received.items()}
    encoded = sensors.encode(worker.vm, worker.net, worker.rest, worker.scale, current["rgb"],
                             current.get("touch"), current["length"], mode=mode)
    require(set(encoded) == set(use), "sensor path")
    stored = {k: to_device(batch[k]) for k in use}
    eps = torch.stack([keyed_noise(TASK, e, t) for e, t, _ in tapes]).to(worker.device)
    def evaluate(features, observe=None):
        return physical(worker.model, worker.norm, features, current["state"], eps, observe).cpu().numpy()
    calls = []

    def observe(o):
        require(torch.equal(o["y"][0], o["c"][0]) and "gf" not in o and "f" not in o,
                "invalid history / feed-through path")
        require(("gq" in o) == (parent(mode) == "NF"), "tactile gate")
        if mode == "NF_SHARED":
            require(torch.equal(o["u"], o["u"][:, :1].expand_as(o["u"])), "unshared tactile message")
        calls.append(1)

    raw, cached = evaluate(encoded), evaluate(stored)
    np.testing.assert_array_equal(raw, evaluate(encoded, observe))
    require(len(calls) == 20, "midpoint call count")
    return dict(valid=True, observer_exact=True, calls=len(calls), length=batch["length"].tolist(),
                keys=ids[rows].tolist(), fields=list(use), raw_vs_stored=difference(raw, cached),
                raw_vs_validation=difference(raw, ref[rows]), stored_vs_validation=difference(cached, ref[rows]),
                noise_sha256=wire.fingerprint(eps.cpu().numpy()))
