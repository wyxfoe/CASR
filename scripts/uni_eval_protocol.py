"""Bind original numeric trial frames to one immutable UniVTAC campaign job."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from campaign_shared import digest, SCENES
from openvitac_transfer import receive, send
from tacmind_rollout import checksum, require
from univtac_data import EXEC, H, MODES, SEEDS, TASK


OFFICIAL = ("envs/grasp_classify.py", "envs/_base_task.py", "envs/robot/robot_cfg.py",
            "envs/robot/robot.py", "envs/sensors/tactile.py",
            "../IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation.py")
CLEAN51 = "af67272242494e07ed5700793a0feac5c9eeca523c7fa0b30799d1a571221f64"


def implementation(job):
    names = ["campaign_shared", "uni_eval_worker", "uni_eval_sim", "uni_eval_protocol", "casr_stdio",
             "eval_univtac", "eval_fm_boundary", "univtac_data", "univtac_worker", "openvitac_transfer",
             "fm_vision_probe", "openvitac_fm", "openvitac_readout", "train_univtac", "train_tacmind",
             "train_casr_crossed", "tacmind_features", "openvitac_policy", "train_openvitac_native"]
    if job["schema"] != "S1":
        names.append("uni_state_load")
    return {k + ".py": checksum(Path(__file__).with_name(k + ".py")) for k in names}


def binary(value):
    require(re.fullmatch("[a-f0-9]{64}", value) is not None, "invalid SHA-256")
    return np.frombuffer(bytes.fromhex(value), dtype="u1")


def match(packet, expected):
    require(set(packet) == set(expected), "wrong packet fields")
    for k, v in expected.items():
        a = np.asarray(v)
        require(packet[k].dtype == a.dtype and np.array_equal(packet[k], a), "peer mismatch: " + k)


def identity(job, archive, code):
    require(SEEDS == SCENES and list(SEEDS) == job["scenes"] and TASK == job["task"]
            and EXEC == job["prefix"] == 8 and H == job["horizon"] == 16, "protocol drift")
    return dict(job=binary(digest(job)), checkpoint=binary(job["checkpoint_sha256"]),
                archive=binary(archive), implementation=binary(digest(code)))


def request_id(job, scene, t):
    require(scene in SCENES and 0 <= t < 300 and t % EXEC == 0, "invalid planning step")
    return dict(job=binary(digest(job)), key=np.array([MODES.index(job["mode"]), scene, t], "i8"))


def packet_name(job, scene, t):
    return f'{job["job_id"]}_{scene}_{job["mode"]}_{t:03d}.npz'


def accept(header, packet, job, scene, t):
    """A job envelope authenticates the original mode, scene and absolute command index."""
    expected = request_id(job, scene, t)
    match(header, expected)
    require(set(packet) == {"key", "state", "rgb", "touch"}, "unexpected policy field")
    match({"key": packet["key"]}, {"key": expected["key"]})
    return {k: packet[k] for k in ("state", "rgb", "touch")}


def end_id(job, scene, calls):
    require(scene in SCENES and 1 <= calls <= 38, "bad episode count")
    return dict(job=binary(digest(job)), end=np.array([scene, calls], "i8"))


class TrialChannel:
    """Prefix each original sendall frame with its job key, and check the echo before the reply."""
    def __init__(self, channel, job, scene):
        self.channel, self.job, self.scene = channel, job, scene
        self.calls = 0

    def sendall(self, frame):
        key = request_id(self.job, self.scene, self.calls * EXEC)
        send(self.channel, **key)
        self.channel.sendall(frame)
        match(receive(self.channel), key)
        self.calls += 1

    def recv(self, size):
        return self.channel.recv(size)

    def finish(self, row):
        require(row["replans"] == self.calls == (row["steps"] + EXEC - 1) // EXEC, "incomplete episode")
        key = end_id(self.job, self.scene, self.calls)
        send(self.channel, **key)
        ack = receive(self.channel)
        receipt = ack.pop("receipt").tobytes().hex()
        binary(receipt)
        match(ack, key)
        return receipt
