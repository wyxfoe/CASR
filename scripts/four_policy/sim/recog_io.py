"""Two-frame Recog 07 VT wire format. No Kit, benchmark or simulator imports."""
from __future__ import annotations

from collections import deque
import json
import time

import numpy as np

from four_policy.sim.contract import RECOG, key, noise_seed
from recog07_freeze_rollout_io import MAX_STEPS, SENSORS, SHAPES, encoded, sha_array
from tacmind_rollout import PREFIX, receive, require, send
from uni_eval_protocol import binary, match

IMAGE_KEYS = tuple("observation.images."+k for k in ("front", "wrist", "left", "right"))


def route(ids, t):
    key(RECOG, ids["method"], ids["seed"], ids["scene"])
    require(ids["task"] == RECOG and type(t) is int and 0 <= t < MAX_STEPS and t % PREFIX == 0,
            "wrong Recog planning clock")
    return dict(key=np.array([ids["seed"], ids["scene"], t], "i8"),
                checkpoint=binary(ids["checkpoint_sha256"]))


def check_inputs(data, t):
    require(set(data) == {"state", *SENSORS}, "only current and previous VT observations allowed")
    require(data["state"].dtype == np.float32 and data["state"].shape == (2, 9)
            and np.isfinite(data["state"]).all(), "invalid joint history")
    for name, shape in SHAPES.items():
        require(data[name].dtype == np.uint8 and data[name].shape == (2, *shape), "bad RGB " + name)
    if t == 0:
        require(all(np.array_equal(x[0], x[1]) for x in data.values()), "invalid DP first-frame padding")
    return {k: sha_array(x) for k, x in data.items()}


def check_evidence(record, rng):
    require(record["noise_seed"] == rng and set(record["input_sha256"]) == {"observation.state", *IMAGE_KEYS}
            and set(record["feature_var"]) == set(IMAGE_KEYS), "missing normalized VT input")
    for value in record["input_sha256"].values():
        binary(value)
    for name in IMAGE_KEYS:
        values = np.asarray(record["feature_var"][name])
        require(values.shape == (2,) and np.isfinite(values).all() and (values >= 0).all(),
                "invalid per-frame feature evidence")


def infer(ids, t, packet, policy, predict):
    """Worker-side single draw. The only tensors the policy gets are state and four RGB streams."""
    expected = route(ids, t)
    match({k: packet[k] for k in expected}, expected)
    data = {k: v for k, v in packet.items() if k not in expected}
    digests = check_inputs(data, t)
    rng = noise_seed(RECOG, ids["scene"], t)
    evidence = {}
    start = time.perf_counter()
    target = predict(policy, data["state"], {k: data[k] for k in SENSORS}, rng, evidence=evidence)
    elapsed = 1000*(time.perf_counter()-start)
    check_evidence(evidence, rng)
    require(target.shape == (16, 8) and target.dtype == np.float32 and np.isfinite(target).all(),
            "worker must return all 16 raw DP slots")
    return dict(expected, target=target, latency_ms=elapsed,
                evidence=np.frombuffer(encoded(dict(worker=evidence, input_sha256=digests)), "u1"))


class Runner:
    # The native bridge returns raw HWC bytes for all tactile_views, including the two cameras.
    views = ()
    tactile_views = SENSORS
    needs_observation = True

    def __init__(self, sock, ids):
        self.sock, self.g = sock, ids
        self.step = None
        self.consumed = self.finished = False
        self.history, self.pending = deque(maxlen=2), deque()
        self.requests, self.chunks, self.plans = [], [], []

    def reset(self):
        require(self.consumed and self.step is None and not self.finished, "unexpected DP reset")
        self.step = 0

    def plan(self):
        t = self.step
        require(not self.pending and t == PREFIX*len(self.plans), "unexpected DP replan")
        route_id = route(self.g, t)
        indices = [max(0, t-1), t]
        inputs = {k: np.stack([x[k] for x in self.history]) for k in ("state", *SENSORS)}
        digests = check_inputs(inputs, t)
        start = time.perf_counter()
        send(self.sock, **route_id, **inputs)
        reply = receive(self.sock)
        elapsed = 1000*(time.perf_counter()-start)
        target = reply.pop("target")
        latency = float(reply.pop("latency_ms"))
        evidence = json.loads(reply.pop("evidence").tobytes())
        match(reply, route_id)
        require(evidence["input_sha256"] == digests and target.shape == (16, 8)
                and target.dtype == np.float32 and np.isfinite(target).all()
                and 0 <= latency <= elapsed, "invalid DP response")
        rng = noise_seed(RECOG, self.g["scene"], t)
        check_evidence(evidence["worker"], rng)
        clocks = dict(t=t, rng=rng, latency_ms=latency, roundtrip_ms=elapsed)
        self.plans.append(dict(**clocks, target=target))
        self.requests.append(dict(self.g, **clocks, time_s=t*.05, executed=0, rgb_indices=indices,
                                  touch_indices=indices, uses_touch=True, input_sha256=digests,
                                  worker=evidence["worker"], prediction_sha256=sha_array(target)))
        self.chunks.append(target)
        self.pending.extend(target[1:1+PREFIX])

    def select_action(self, observation):
        import torch

        require(self.step is not None and self.step < MAX_STEPS and not self.finished,
                "action outside leased Recog scene")
        # Store every pre-action boundary, including the last step of each pending prefix.
        frame = {k: observation["observation.images."+k].detach().cpu().numpy().copy() for k in SENSORS}
        frame["state"] = observation["observation.state"].detach().cpu().numpy().astype("f", copy=True)
        if self.step == 0:
            self.history.append(frame)
        self.history.append(frame)
        if not self.pending:
            self.plan()
        self.step += 1
        return torch.from_numpy(self.pending.popleft().copy()[None])
