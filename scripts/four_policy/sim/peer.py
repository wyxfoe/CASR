"""An inherited socket pair isolates the native LeRobot interpreter from Isaac/Kit."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import socket
import subprocess

import numpy as np

from four_policy.sim.contract import NATIVE, RECOG, SCRIPTS, UNI, key, model_dir
from recog07_freeze_rollout_io import encoded
from tacmind_rollout import checksum, read, receive, require, send
from uni_eval_protocol import binary, match
from univtac_vt_data import ARMS
from univtac_vt_protocol import check_packet


def environment(python, extra):
    """Construct from scratch. Never forward Kit's PATH, PYTHONPATH or dynamic linker options."""
    env = {k: os.environ[k] for k in (
        "HOME", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "TMPDIR", "XDG_CACHE_HOME",
        "HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR"
    ) if k in os.environ}
    prefix = python.parent.parent
    paths = [str(SCRIPTS), str(SCRIPTS.parent)]
    for name in extra.split(os.pathsep):
        if name:
            require(Path(name).is_absolute(), "absolute worker module paths required")
            paths.append(name)
    env.update(PATH=f"{python.parent}:/usr/bin:/bin", PYTHONPATH=os.pathsep.join(paths),
               CONDA_PREFIX=str(prefix), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               WANDB_MODE="disabled", MALLOC_ARENA_MAX="2")
    if os.environ.get("CASR_WORKER_LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = os.environ["CASR_WORKER_LD_LIBRARY_PATH"]
    return env


def external_peer(root):
    name = os.environ.get("CASR_SIM_PEER")
    if not name:
        return None
    path = Path(name)
    require(path.is_absolute() and path.is_relative_to(root) and path.resolve() == path
            and path.is_socket(), "CASR_SIM_PEER must be a UNIX socket inside the run")
    return path


@contextmanager
def local_worker(args):
    endpoint = external_peer(args.root)
    if endpoint is not None:
        # The controller owns the relay and the remote peer. Never spawn a fallback.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(900)
            channel.connect(str(endpoint))
            match(receive(channel), dict(ready=np.int64(1)))
            yield channel
            send(channel)
        return
    server, client = socket.socketpair()
    with server, client:
        python = args.worker.absolute()
        cmd = [str(python), "-u", "-m", "four_policy.sim.peer", "--fd", str(client.fileno()),
               "--root", str(args.root), "--task", args.task, "--cache", str(args.cache)]
        process = subprocess.Popen(cmd, cwd=args.root, env=environment(python, args.worker_path),
                                   pass_fds=(client.fileno(),), stdin=subprocess.DEVNULL)
        client.close()
        server.settimeout(900)
        try:
            match(receive(server), dict(ready=np.int64(1)))
            yield server
            send(server)
            require(process.wait(timeout=90) == 0, "native worker shutdown failed")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)


def binding(ids):
    return dict(begin=np.array([ARMS.index(ids["method"]), ids["seed"], ids["scene"]], "i8"),
                checkpoint=binary(ids["checkpoint_sha256"]), claim=binary(ids["job_sha256"]))


def begin(sock, ids):
    packet = binding(ids)
    send(sock, **packet)
    reply = receive(sock)
    report = json.loads(reply.pop("report").tobytes())
    match(reply, packet)
    # Check all digests supplied by the controller before allowing either native reset.
    for name in ("checkpoint_sha256", "completed_sha256", "manifest_sha256"):
        if name in ids:
            require(report[name] == ids[name], "worker mismatch " + name)
    require(report["train_seed"] == ids["seed"], "worker training seed mismatch")
    return report


def finish(sock, ids, calls):
    packet = dict(end=np.array([ids["seed"], ids["scene"], calls], "i8"))
    send(sock, **packet)
    match(receive(sock), packet)


def load_policy(args, ids, device):
    folder = model_dir(args.root, ids)
    weight = ids["checkpoint_sha256"]
    stamp = read(folder / "completed.json")
    require(stamp["steps"] == 8000 and stamp["sha256"]["model.safetensors"] == weight
            and stamp["sha256"]["manifest.json"] == checksum(folder / "manifest.json"),
            "unbound training record")
    meta = read(folder / "manifest.json")
    require(meta["seed"] == ids["seed"] and meta["task"] in (ids["task"], NATIVE[ids["task"]]),
            "wrong task or training seed")
    report = dict(checkpoint_sha256=weight, completed_sha256=checksum(folder / "completed.json"),
                  manifest_sha256=stamp["sha256"]["manifest.json"], train_seed=ids["seed"])
    if args.task == UNI:
        from four_policy.uni_vt.worker import load, predict

        policy = load(folder, ids["method"], ids["seed"], args.cache, device=device)
        require(policy.weight == weight, "wrong UniVTAC checkpoint")
        report.update(preflight=policy.report, stats=meta["config"]["stats"])
    else:
        from four_policy.recog_dp.deploy_check import replay
        from four_policy.recog_dp.worker import load_model, predict

        policy = load_model(folder, device, expected_sha256=weight, seed=ids["seed"])
        probe = dict(episode=1201007, requests=[])
        with np.load(folder / "probe.npz", allow_pickle=False) as z:
            probe["passed"] = replay(policy, dict(z), read(folder / "worker_check.json"), probe)
        require(probe["passed"], "Recog worker mismatch: " + json.dumps(probe))
        report.update(preflight=probe, stats=meta["stats"])
    print("MODEL_READY", args.task, folder.name, weight, flush=True)
    return policy, predict, report


def episode(sock, ids, policy, predict):
    scene, task = ids["scene"], ids["task"]
    stride, limit = (8, 300) if task == UNI else (4, 552)
    calls = 0
    while True:
        packet = receive(sock)
        if "end" in packet:
            require(calls > 0, "empty episode")
            match(packet, dict(end=np.array([ids["seed"], scene, calls], "i8")))
            send(sock, **packet)
            return
        t = calls * stride
        require(t < limit, "excess policy request")
        if task == UNI:
            check_packet(packet, f'{scene}_{ids["method"]}_tactile', t)
            response = predict(policy, scene, t, packet["raw"], packet["images"])
        else:
            from four_policy.sim.recog_io import infer

            response = infer(ids, t, packet, policy, predict)
        send(sock, **response)
        calls += 1


def serve(args, sock):
    import torch

    require(torch.cuda.device_count() == 1, "expected exactly one leased GPU")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    previous = loaded = None
    send(sock, ready=np.int64(1))
    while packet := receive(sock):
        arm, seed, scene = map(int, packet["begin"])
        require(0 <= arm < len(ARMS), "unknown VT method")
        ids = key(args.task, ARMS[arm], seed, scene)
        ids.update(checkpoint_sha256=packet["checkpoint"].tobytes().hex(), job_sha256=packet["claim"].tobytes().hex())
        match(packet, binding(ids))
        model = (arm, seed, ids["checkpoint_sha256"])
        if previous != model:
            loaded = None
            gc.collect()
            torch.cuda.empty_cache()
            loaded = load_policy(args, ids, "cuda:0")
            previous = model
        send(sock, **packet, report=np.frombuffer(encoded(loaded[2]), "u1"))
        episode(sock, ids, loaded[0], loaded[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=[UNI, RECOG], required=True)
    parser.add_argument("--cache", type=Path)
    opts = parser.parse_args()
    opts.cache = opts.cache or opts.root / "cache" / UNI
    with socket.socket(fileno=opts.fd) as endpoint:
        serve(opts, endpoint)
