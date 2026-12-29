"""One resident renderer, one local ACT worker, one explicitly dispatched key at a time."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

from adaptive_tac_archive import write_plans
from adaptive_tac_rollout import Episode, settings
from adaptive_tac_scenes import NATIVE_TASK, registry
from paper_nf.A.archive import seal
from paper_nf.A.contract import (SCRIPTS, check_packet, folder, inputs, key, output,
                                 validate_preflight)
from recog07_freeze_rollout_io import (FRAME_BYTES, MAX_STEPS, SENSORS, encoded, publish,
                                      sha_array, sync_dir)
from recog07_freeze_rollout_observer import Recorder, watch
from recog07_freeze_rollout_static import resolve
from tacmind_rollout import PREFIX, checksum, read, receive, require, send


class Runner:
    """The CurrentFrameRunner contract, with hashes before transport and applied-prefix logging."""

    views = ()
    tactile_views = SENSORS
    needs_observation = True

    def __init__(self, sock, ids):
        self.sock, self.g = sock, ids
        self.step = None
        self.consumed = self.finished = False
        self.pending = deque()
        self.requests, self.chunks, self.plans = [], [], []

    def reset(self):
        require(self.consumed and self.step is None and not self.finished, "unexpected ACT reset")
        self.step = 0

    def plan(self, packet):
        t = self.step
        require(not self.pending and t % PREFIX == 0, "unconsumed ACT prefix")
        check_packet(packet)
        digests = {k: sha_array(x) for k, x in packet.items()}
        start = time.perf_counter()
        send(self.sock, key=np.array([self.g["seed"], self.g["scene"], t]), **packet)
        reply = receive(self.sock)
        elapsed = (time.perf_counter()-start)*1000
        target, latency = reply["target"], float(reply["latency_ms"])
        require(target.shape == (16, 8) and target.dtype == np.float32 and np.isfinite(target).all()
                and 0 <= latency <= elapsed, "bad native ACT reply")
        clocks = dict(t=t, latency_ms=latency, roundtrip_ms=elapsed)
        self.plans.append(dict(**clocks, target=target))
        self.requests.append(dict(**self.g, **clocks, time_s=t*.05, executed=0, rgb_indices=[t],
                                  touch_indices=[t], uses_touch=True, input_sha256=digests,
                                  prediction_sha256=sha_array(target)))
        self.chunks.append(target)
        self.pending.extend(target[:PREFIX])

    def select_action(self, observation):
        import torch

        require(self.step is not None and self.step < MAX_STEPS and not self.finished, "outside ACT scene")
        if not self.pending:
            images = {k: observation["observation.images."+k].detach().cpu().numpy() for k in SENSORS}
            state = observation["observation.state"].detach().cpu().numpy().astype("f")
            self.plan(dict(state=state, **images))
        self.step += 1
        return torch.from_numpy(self.pending.popleft().copy()[None])


@contextmanager
def worker(args, revision):
    """Keep Kit libraries out of the original worker interpreter."""
    env = {k: os.environ[k] for k in ("HOME", "CUDA_VISIBLE_DEVICES", "TMPDIR", "XDG_CACHE_HOME",
                                     "LANG", "LC_ALL", "TORCH_HOME", "CUDA_CACHE_PATH") if k in os.environ}
    python = args.worker.absolute()
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PATH=str(python.parent)+":/usr/bin:/bin")
    if args.worker_path:
        env["PYTHONPATH"] = args.worker_path
    sock, child = socket.socketpair()
    with sock, child:
        command = [str(python), "-u", str(Path(__file__).with_name("act.py")), "_worker",
                   "--fd", str(child.fileno()), "--root", str(args.root), "--revision", revision,
                   "--preflight", str(args.preflight)]
        proc = subprocess.Popen(command, env=env, cwd=args.root, pass_fds=(child.fileno(),))
        child.close()
        sock.settimeout(360)
        try:
            require(int(receive(sock)["ready"]) == 1, "ACT startup failed")
            yield sock
            send(sock)
            require(proc.wait(timeout=60) == 0, "ACT worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def execute(app, sock, root, path, ids, reg, meta, evidence):
    from benchmark.backends.gsmini import environment
    from benchmark.learning import evaluation_env, reporting
    from benchmark.learning.evaluation import evaluate
    from benchmark.scene.perturbations import EvalPerturbationSpec

    seed, scene = ids["seed"], ids["scene"]
    layout = next(r for r in reg["scenes"] if r["scene"] == scene)
    require(layout["group"] == ids["group"], "scene group mismatch")
    schedule = reg["schedules"][ids["group"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(path.parent).free >= FRAME_BYTES*(MAX_STEPS+1) + (64 << 20),
            "insufficient storage for lossless ACT scene")
    send(sock, begin=np.array([seed, scene]))
    reply = receive(sock)
    require(reply["begin"].tolist() == [seed, scene] and reply["checkpoint"].item() == ids["checkpoint_sha256"],
            "worker did not bind the requested model")
    runner = Runner(sock, ids)
    gate = Episode(path, runner)
    rec = Recorder(path, runner)
    full = dict(**ids, **evidence, layout=layout)
    rec.info.update(full)
    # The native evaluator uses the same raw observation bridge as devrecog07acta.
    meta = deepcopy(meta)
    opts, run = settings(root, path, ids, meta, schedule, EvalPerturbationSpec(), runner)
    run.checkpoint = folder(root, seed) / "model.safetensors"
    try:
        with watch(gate, rec, meta, evaluation_env, environment, reporting):
            evaluate(app, opts, {}, run=run)
        require(gate.initialized and rec.started, "missing reset or settled state")
    except BaseException as exc:
        rec.gap("execution", exc)
        raise
    finally:
        if gate.created:
            rec.passive("finalize", rec.close)
            rec.passive("plans", write_plans, path, runner.plans)
            receipt = seal(path, full, rec.gaps.values())
    return receipt


def queue(directory, records, revision, evaluate):
    """Acknowledge a single immutable controller claim. No job creation, scan, retry or resume."""
    directory.mkdir(parents=True, exist_ok=True)
    ready, active, done, stop = (directory / n for n in ("ready.json", "active.json", "done.json", "STOP"))
    require(directory.resolve() == directory and not os.path.lexists(active), "linked or stale queue")
    seen = set()
    print("ACT_READY", directory, flush=True)
    while not stop.exists():
        if os.path.lexists(done) or not ready.exists():
            time.sleep(.1)
            continue
        require(ready.is_file() and not ready.is_symlink() and not os.path.lexists(active), "invalid ACT queue")
        ready.rename(active)
        sync_dir(directory)
        path = None
        try:
            job = read(active)
            path = output(job, records)
            seed, scene = job["seed"], job["scene"]
            pair = (seed, scene)
            require(pair not in seen and job.get("revision", revision) == revision, "duplicate or wrong revision")
            seen.add(pair)
            ids = dict(key(*pair), **records[seed], train_seed=seed, scene_seed=scene, revision=revision)
            receipt = evaluate(path, ids, checksum(active))
            require(receipt["archive_complete"], "incomplete scene, inspect failed.json")
            publish(done, dict(ok=True, out=str(path), **receipt))
        except BaseException as exc:
            failed = path / "failed.json" if path else None
            details = read(failed) if failed and failed.is_file() else {}
            publish(done, dict(ok=False, out=str(path) if path else None, error=str(exc), **details))
            raise
        active.unlink()
        sync_dir(directory)


def catalog(root):
    # The pinned registry checks benchmark.__file__ against a canonical directory.
    # Resolve only the read-only source tree. Controller output stays entirely separate.
    base = (root / "TacMind").resolve(strict=True).parent
    require((root / "hdf5" / NATIVE_TASK).resolve(strict=True) ==
            (base / "hdf5" / NATIVE_TASK).resolve(strict=True), "different source and simulation catalogs")
    reg = registry(base)
    meta, schedule = resolve(base)
    require(schedule == reg["schedules"]["T1"] and reg["t2_target_slots"] == [8, 7, 0],
            "changed native schedule or scene set")
    return reg, meta


def run(args):
    import re

    require(re.fullmatch("[0-9a-f]{40}", args.revision), "provide deployment Git SHA")
    sys.argv[1:] = []
    check = read(args.preflight)
    original = check["inputs"]["revision"]
    expected = inputs(args.root, original)
    validate_preflight(check, expected)
    reg, meta = catalog(args.root)
    names = ("paper_nf/A/act", "paper_nf/A/rollout", "paper_nf/A/archive", "adaptive_tac_rollout",
             "adaptive_tac_archive", "adaptive_tac_scenes", "eval_tacmind", "tacmind_observer",
             "openvitac_transfer", "recog07_freeze_rollout_io", "recog07_freeze_rollout_static",
             "recog07_freeze_rollout_archive", "recog07_freeze_rollout_observer")
    sources = {k+".py": checksum(SCRIPTS / (k+".py")) for k in names}
    evidence = dict(code_sha256=dict(sources, **expected["code_sha256"]), upstream=reg["source"],
                    preflight_sha256=checksum(args.preflight), worker_revision=original,
                    scenes_sha256=hashlib.sha256(encoded(reg)).hexdigest())
    from benchmark.backends.gsmini.execution import load_app_launcher, simulation_app

    launcher = load_app_launcher()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    launcher.add_app_launcher_args(parser)
    opts = parser.parse_args(["--headless", "--device", "cuda:0", "--enable_cameras", "--kit_args",
                              "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"])
    with simulation_app(launcher(opts)) as app, worker(args, original) as sock:
        def one(path, ids, claim):
            return execute(app, sock, args.root, path, ids, reg, meta, dict(evidence, job_sha256=claim))
        queue(args.queue.absolute(), expected["models"], args.revision, one)
