"""Local, one-scene native Worker bridge. Kit only imports the client side."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np

import recog07_freeze_dispatch as dispatch
from recog07_freeze_common import MODES, SCENES, WINDOWS, frames, history, pack_history, require
from recog07_freeze_rollout_archive import identity
from recog07_freeze_rollout_io import MAX_STEPS, SENSORS, TICKS, VAL, encoded, sha_array
from tacmind_rollout import PREFIX, checksum, preprocess, read, receive, send

CODE = Path(__file__).resolve().parents[1]


def arguments(*, child=False):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--window", required=True, choices=WINDOWS)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--scene", required=True, type=int, choices=SCENES)
    p.add_argument("--grant", required=True, type=Path)
    if child:
        p.add_argument("--fd", required=True, type=int)
    a = p.parse_args()
    a.run, a.grant = a.run.resolve(), a.grant.resolve()
    return a


def authorize(a):
    sha = read(a.grant)["policy_sha256"]
    g = dispatch.authorize(a.grant, a.run, a.window, a.mode, scene=a.scene, policy_sha256=sha)
    require(os.environ["CUDA_VISIBLE_DEVICES"] == g["gpu"] and g["gpu"].startswith("GPU-")
            and CODE == a.run / "src" / g["git"]
            and checksum(CODE / "source.sha256") == os.environ["CASR_PACKAGE_SHA256"],
            "wrong leased device or release")
    identity(g)
    return g


def start_path(run, g):
    return run / "control/starts" / (dispatch.ticket_key(g) + ".json")


def started(run, grant, pid):
    marker = start_path(run, grant)
    row = read(marker)
    require(row["pid"] == pid and row["grant_sha256"] == os.environ["CASR_GRANT_SHA256"]
            and all(row[k] == v for k, v in grant.items()), "missing or unrelated start marker")
    return checksum(marker)


def deployment(run, g, sensor, sources):
    from recog07_freeze_worker import TOLERANCE, check_path

    folder = dispatch.result_dir(run, g["window"], g["mode"])
    check = check_path(run, g["window"], g["mode"], g["policy_sha256"])
    path = check / "completed.json"
    data = read(path)
    require(not (check / "failed.json").exists() and data["passed"] is True
            and all(data[k] == g[k] for k in ("window", "mode", "train_seed", "policy_sha256", "git", "task"))
            and data["sensor"] == sensor and data["source_sha256"] == sources
            and data["train_receipt_sha256"] == checksum(folder / "completed.json")
            and data["validation_sha256"] == checksum(folder / "val.npz")
            and data["episode"] == VAL and data["resets"] == 0 and data["ticks"] == list(TICKS)
            and [r["t"] for r in data["rows"]] == list(TICKS)
            and all(r["exact"] is True and r["validation"]["passed"] is True
                    and r["validation"]["arm_rad"] <= .005 and r["validation"]["gripper"] <= .05
                    and all(r[k]["rel_l2"] <= limit for k, limit in TOLERANCE.items())
                    for r in data["rows"]), "deployment check missing, stale or outside limits")
    return checksum(path)


def wire(x):
    return np.frombuffer(encoded(x), dtype="u1")


def unpack(x):
    require(x.ndim == 1 and x.dtype == np.uint8, "bad packet metadata")
    return json.loads(x.tobytes())


def inputs(packet):
    return {k: sha_array(v) for k, v in packet.items()}


def respond(worker, g, t, packet):
    require(set(packet) == {"key", "rgb", "touch", "state"} and 0 <= t < MAX_STEPS
            and t % PREFIX == 0 and unpack(packet.pop("key")) == dict(**g, t=t),
            "wrong request, observation fields or replan order")
    hashes = inputs(packet)
    target = worker.predict(g["scene_seed"], t, **packet)
    meta = dict(**g, t=t, noise_sha256=worker.noise_sha256, input_sha256=hashes,
                prediction_sha256=sha_array(target), tactile_stats=worker.last_stats[0])
    return dict(meta=wire(meta), target=target)


def serve(sock, a, grant):
    from recog07_freeze_worker import Worker, source_hashes

    g = identity(grant)
    worker = Worker(a.run.parent, a.run)
    worker.load(a.window, a.mode, policy_sha256=g["policy_sha256"])
    deploy_sha = deployment(a.run, g, worker.sensor, source_hashes())
    send(sock, ready=wire(dict(**g, deploy_sha256=deploy_sha, pid=os.getpid())))
    t = 0
    while True:
        packet = receive(sock)
        if not packet:
            return
        if t == 0:
            started(a.run, grant, os.getppid())
        send(sock, **respond(worker, g, t, packet))
        t += PREFIX


class Runner:
    views = ()
    tactile_views = SENSORS  # upstream's field for raw HWC bytes, including RGB cameras
    needs_observation = True

    def __init__(self, sock, grant, ready):
        self.sock, self.g, self.ready = sock, identity(grant), ready
        self.consumed = self.finished = False
        self.step = None
        self.requests, self.chunks = [], []

    def reset(self):
        require(self.consumed and self.step is None and not self.finished, "unspent or repeated episode")
        self.rows, self.pending = deque(maxlen=32), deque()
        self.step = 0

    def select_action(self, observation):
        import torch

        t = self.step
        require(t is not None and t < MAX_STEPS and not self.finished, "outside active scene")
        self.rows.append(preprocess(observation))
        if t % PREFIX == 0:
            require(not self.pending, "unexpected queued action")
            start = time.perf_counter()
            packet = pack_history(self.rows, self.g["window"])
            key = dict(**self.g, t=t)
            send(self.sock, key=wire(key), **packet)
            reply = receive(self.sock)
            latency = (time.perf_counter() - start) * 1000
            require(set(reply) == {"target", "meta"}, "unexpected reply")
            target, meta = reply["target"], unpack(reply["meta"])
            require(target.shape == (16, 8) and target.dtype == np.float32 and np.isfinite(target).all()
                    and all(meta[k] == v for k, v in key.items()) and meta["input_sha256"] == inputs(packet)
                    and meta["prediction_sha256"] == sha_array(target), "mismatched Worker response")
            meta.update(time_s=t * .05, latency_ms=latency, rgb_indices=frames(t, self.g["window"]).tolist(),
                        touch_indices=history(t).tolist(), executed=0)
            self.requests.append(meta)
            self.chunks.append(target)
            self.pending.extend(target[:PREFIX])
        self.step += 1
        return torch.from_numpy(self.pending.popleft().copy()[None])


def worker_env(root):
    names = ("HOME", "TMPDIR", "XDG_CACHE_HOME", "LANG", "LC_ALL", "TZ", "CASR_GIT_REVISION",
             "CASR_GRANT_SHA256", "CASR_PACKAGE_SHA256", "CASR_GPU_UUID", "CUDA_VISIBLE_DEVICES")
    env = {k: os.environ[k] for k in names if k in os.environ}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="3", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONNOUSERSITE="1",
               TACLOOP_JEPA_DIR=str(root / "jepa"), PATH=f"{root}/worker/bin:/usr/bin:/bin",
               PYTHONPATH=f"{CODE}/scripts:{CODE}",
               HDF5_PLUGIN_PATH=str(root / "worker/lib/python3.10/site-packages/hdf5plugin/plugins"))
    return env


@contextmanager
def service(a, grant):
    """One connected peer, inherited descriptor, no listener or reconnect."""
    root = a.run.parent
    sock, child = socket.socketpair()
    with sock, child:
        cmd = [str(root / "worker/bin/python"), "-u", str(Path(__file__).resolve()),
               "--run", str(a.run), "--window", a.window, "--mode", a.mode,
               "--scene", str(a.scene), "--grant", str(a.grant), "--fd", str(child.fileno())]
        proc = subprocess.Popen(cmd, pass_fds=(child.fileno(),), cwd=CODE, env=worker_env(root))
        child.close()
        sock.settimeout(360)
        try:
            ready = unpack(receive(sock)["ready"])
            require(identity(ready) == identity(grant) and ready["pid"] == proc.pid
                    and dispatch.valid_hash(ready["deploy_sha256"]), "unrelated Worker")
            print("WORKER_READY", ready, flush=True)
            yield Runner(sock, grant, ready)
            send(sock)
            require(proc.wait(timeout=60) == 0, "Worker exited with error")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    args = arguments(child=True)
    with socket.socket(fileno=args.fd) as peer:
        require(peer.family == socket.AF_UNIX and peer.type == socket.SOCK_STREAM, "expected socketpair")
        serve(peer, args, authorize(args))
