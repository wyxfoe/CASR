"""Run only dispatched Recog 07 jobs, in one resident Isaac app with fresh native scenes.

One-shot: --root BASE --socket SOCK --mode Full --seed 0 --scene 9000 --out DIR
Resident: --root BASE --socket SOCK --queue Q
The dispatcher atomically publishes Q/ready.json with mode, seed, scene, out.
Consume Q/done.json before publishing another job. Q/STOP terminates when idle.
Only the controller assigns jobs and chooses the inference and rendering devices.
"""
from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

from adaptive_tac_archive import identity, indices, plan_arrays, seal, write_plans
from adaptive_tac_scenes import MODES, NATIVE_TASK, SCENES, TASK, key, registry
from recog07_freeze_rollout_io import (FRAME_BYTES, MAX_STEPS, SENSORS, encoded, now, publish,
                                      sha_array, sync_dir)
from recog07_freeze_rollout_observer import Recorder, watch
from recog07_freeze_rollout_static import resolve
from tacmind_rollout import PREFIX, checksum, preprocess, read, require


def output(job):
    expected = key(job["mode"], job["seed"], job["scene"])
    path = Path(job["out"])
    require(job.get("task", TASK) == expected["task"] and path.is_absolute()
            and path.resolve() == path and not path.exists() and not path.is_symlink()
            and path.parts[-4:] == ("rollout", TASK, f'{job["mode"]}_s{job["seed"]}', str(job["scene"])),
            "occupied, linked or mismatched output")
    if "scene_id" in job:
        require(job["scene_id"] == job["scene"], "conflicting scene ID")
    if "train_seed" in job:
        require(job["train_seed"] == job["seed"], "conflicting training seed")
    return path


def packet_hashes(packed, t, state):
    require(set(packed) == {"state", "rgb", "touch", "length"}, "unexpected policy input")
    require(packed["state"].dtype == np.float32 and np.array_equal(packed["state"], state)
            and packed["rgb"].shape == (17, 2, 256, 256, 3)
            and packed["touch"].shape == (32, 2, 28, 16)
            and packed["rgb"].dtype == packed["touch"].dtype == np.uint8
            and np.asarray(packed["length"]).shape == () and np.asarray(packed["length"]).dtype == np.int64
            and packed["length"] == min(t, 31), "wrong adaptive history")
    return {k: sha_array(v) for k, v in packed.items()}


class Runner:
    """Raw HWC sensors from read_policy_observation, physical targets to set_policy_action."""
    views = ()
    tactile_views = SENSORS
    needs_observation = True

    def __init__(self, client, pack, g):
        self.client, self.pack, self.g = client, pack, g
        self.consumed = self.finished = False
        self.step = None
        self.requests, self.chunks, self.plans = [], [], []
        self.observation_s = self.packet_s = 0.

    def reset(self):
        require(self.consumed and self.step is None and not self.finished, "unexpected runner reset")
        self.history, self.pending = deque(maxlen=32), deque()
        self.step = 0

    def select_action(self, observation):
        import torch

        t = self.step
        require(t is not None and t < MAX_STEPS and not self.finished, "outside dispatched episode")
        before = time.perf_counter()
        self.history.append(preprocess(observation))
        self.observation_s += time.perf_counter() - before
        if t % PREFIX == 0:
            require(not self.pending, "unconsumed prefix")
            start = time.perf_counter()
            packed = self.pack(list(self.history))
            digests = packet_hashes(packed, t, self.history[-1][0])
            packed_at = time.perf_counter()
            self.packet_s += packed_at - start
            response = self.client.plan(t, packed)
            received = time.perf_counter()
            # The simulator waits for the entire synchronous request. Worker
            # latency is nested in client time and must not be added twice.
            elapsed = 1000 * (received - start)
            plan = dict(t=t, roundtrip_ms=elapsed, pack_ms=1000 * (packed_at - start),
                        client_ms=1000 * (received - packed_at), **plan_arrays(response))
            target = plan["target"]
            self.requests.append(dict(**self.g, t=t, time_s=t*.05, **indices(t, self.g["mode"]),
                                      executed=0, latency_ms=plan["latency_ms"], roundtrip_ms=elapsed,
                                      pack_ms=plan["pack_ms"], client_ms=plan["client_ms"],
                                      input_sha256=digests, prediction_sha256=sha_array(target),
                                      noise_sha256=sha_array(plan["noise"]), gates_sha256=sha_array(plan["gates"])))
            self.plans.append(plan)
            self.chunks.append(target)
            self.pending.extend(target[:PREFIX])
        self.step += 1
        return torch.from_numpy(self.pending.popleft().copy()[None])


class TimedRecorder(Recorder):
    """Observe wall-clock costs without adding steps, renders, or sensor reads."""
    def __init__(self, folder, runner):
        super().__init__(folder, runner)
        self.capture_s = 0.
        self.initialized_at = self.settled_at = self.last_goal_at = None

    def initialized(self, env, task, meta):
        self.initialized_at = time.perf_counter()
        super().initialized(env, task, meta)

    def settled(self, env):
        super().settled(env)
        self.settled_at = time.perf_counter()

    def capture(self, env, i, last=False):
        before = time.perf_counter()
        super().capture(env, i, last)
        self.capture_s += time.perf_counter() - before

    def scored(self, env, goal):
        super().scored(env, goal)
        self.last_goal_at = time.perf_counter()

    def durations(self, began, worker_ready, entered, ended):
        def diff(a, b):
            return b-a if a is not None and b is not None else None

        return dict(worker_setup_s=diff(began, worker_ready),
                    native_setup_s=diff(worker_ready, entered),
                    scene_init_s=diff(entered, self.initialized_at),
                    settle_and_first_capture_s=diff(self.initialized_at, self.settled_at),
                    control_wall_s=diff(self.settled_at, self.last_goal_at),
                    teardown_s=diff(self.last_goal_at, ended),
                    finalize_s=time.perf_counter()-ended,
                    nested_capture_s=self.capture_s, nested_observation_s=self.runner.observation_s,
                    nested_pack_and_hash_s=self.runner.packet_s,
                    nested_plan_roundtrip_s=sum(p["roundtrip_ms"] for p in self.runner.plans)/1000,
                    nested_client_s=sum(p["client_ms"] for p in self.runner.plans)/1000,
                    nested_worker_s=sum(p["latency_ms"] for p in self.runner.plans)/1000)


class Episode:
    """Guard each physical entry before native stage construction, including failed attempts."""
    def __init__(self, folder, runner):
        self.folder, self.runner = folder, runner
        self.created = self.initialized = False
        self.entered = None

    def enter(self, seed, runner):
        require(runner is self.runner and type(seed) is int and seed == runner.g["scene"]
                and not self.created and not runner.consumed, "duplicate or foreign reset")
        self.entered = time.perf_counter()
        self.folder.mkdir(parents=True, exist_ok=False)
        self.created = True
        sync_dir(self.folder.parent)
        publish(self.folder / "reset_entered.json",
                dict(**runner.g, entered=now(), pid=os.getpid(), consumed=True))
        runner.consumed = True
        print("RESET_ENTERED", runner.g["mode"], runner.g["seed"], seed, flush=True)

    def check_initialization(self, seed):
        require(self.created and self.runner.consumed and seed == self.runner.g["scene"]
                and not self.initialized, "wrong native initialization")
        self.initialized = True

    def unstarted(self, report):
        # The upstream reporter writes on setup errors even before entering session.episode.
        print("UNSTARTED", json.dumps(report, default=str), flush=True)


def settings(root, folder, g, meta, schedule, perturbation, runner):
    scene = g["scene"]
    require(scene in schedule["seeds"] and schedule["max_steps"] == MAX_STEPS
            and not perturbation.enabled, "not a nominal development scene")
    opts = SimpleNamespace(**dict(schedule, seeds=[scene], seed_start=scene), device="cuda:0",
                           policy_type="casr", video_mode="none", perturbation=perturbation,
                           output_dir=folder)
    report = dict(replan_every_steps=PREFIX, model=g["mode"], train_seed=g["seed"],
                  checkpoint_sha256=g["checkpoint_sha256"], revision=g["revision"], development_only=True)
    model = folder.parents[3] / "train" / TASK / folder.parent.name / "model.pt"
    run = SimpleNamespace(task_metadata=meta, dataset=root / "hdf5" / NATIVE_TASK, checkpoint=model,
                          saved_config={}, policy=lambda args, spec: (runner, report))
    return opts, run


def evaluate_one(app, root, gate, rec, meta, schedule):
    from benchmark.backends.gsmini import environment
    from benchmark.learning import evaluation_env, reporting
    from benchmark.learning.evaluation import evaluate
    from benchmark.scene.perturbations import EvalPerturbationSpec

    opts, run = settings(root, gate.folder, rec.runner.g, meta, schedule, EvalPerturbationSpec(), rec.runner)
    # Reuse the established passive boundary and pre-auto-reset observation hooks.
    # evaluate owns the scene, action clipping, integration, terminal monitor and results.json.
    with watch(gate, rec, meta, evaluation_env, environment, reporting):
        evaluate(app, opts, {}, run=run)


def execute(job, app, root, sock, reg, meta, sources, previous=None):
    from adaptive_client import Client
    from adaptive_sensors import pack_history

    folder = output(job)
    registry_digest = hashlib.sha256(encoded(reg)).hexdigest()
    require(job.get("scenes_sha256", registry_digest) == registry_digest, "wrong scene registry")
    folder.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(folder.parent).free >= (MAX_STEPS + 1)*FRAME_BYTES + (64 << 20),
            "insufficient space for one full raw episode")
    scene = job["scene"]
    layout = next(r for r in reg["scenes"] if r["scene"] == scene)
    schedule = reg["schedules"][layout["group"]]
    receipt = gate = rec = None
    began = time.perf_counter()
    try:
        with Client(str(sock)) as client:
            worker = client.reset(TASK, job["mode"], job["seed"], scene)
            worker_ready = time.perf_counter()
            ids = identity(worker, job)
            public = dict(**ids, train_seed=ids["seed"], scene_seed=scene, group=layout["group"])
            runner = Runner(client, pack_history, public)
            gate = Episode(folder, runner)
            rec = TimedRecorder(folder, runner)
            # Privileged task information is confined to the archive, outside the runner.
            g = dict(**public, layout=layout, upstream=reg["source"], scenes_sha256=registry_digest,
                     split_sha256=reg["split_sha256"], code_sha256=sources,
                     dispatched={k: job[k] for k in
                                 ("run_id", "config_hash", "train_hash", "order", "attempt") if k in job})
            rec.info.update(g)
            evaluate_one(app, root, gate, rec, deepcopy(meta), schedule)
            require(gate.initialized and rec.started, "native reset or observation hook did not run")
    except BaseException as exc:
        if rec is not None:
            rec.gap("execution", exc)
        raise
    finally:
        if gate is not None and gate.created:
            ended = time.perf_counter()
            rec.passive("finalize", rec.close)
            rec.passive("plans", write_plans, folder, runner.plans)
            timing = rec.durations(began, worker_ready, gate.entered, ended)
            receipt = seal(folder, g, rec.gaps.values(), timing=timing, began=began, previous=previous)
            print("SCENE_RECEIPT", folder, receipt["official_valid"], receipt["archive_complete"],
                  receipt["success"], receipt["steps"], receipt["gaps"], flush=True)
    require(receipt and receipt["archive_complete"], "scene archive incomplete, inspect failed.json")
    return receipt


def queue(directory, run):
    """One producer and one worker per private directory. Preserve stale active jobs."""
    directory.mkdir(parents=True, exist_ok=True)
    require(directory.resolve() == directory, "linked queue")
    ready, active, done, stop = (directory / name for name in ("ready.json", "active.json", "done.json", "STOP"))
    require(not os.path.lexists(active), "prior active.json requires controller reconciliation")
    seen = set()
    print("TAC_READY", directory, flush=True)
    while not stop.exists():
        if done.exists() or not ready.exists():
            time.sleep(.1)
            continue
        require(ready.is_file() and not ready.is_symlink() and not os.path.lexists(active), "invalid queue state")
        ready.rename(active)
        sync_dir(directory)
        job = {}
        try:
            job = read(active)
            folder = output(job)
            token = (job["mode"], job["seed"], job["scene"])
            require(token not in seen, "logical key already dispatched")
            seen.add(token)
            receipt = run(job)
            reply = dict(ok=True, out=str(folder), **receipt)
        except BaseException as exc:
            # Leave active.json for explicit inspection after any infrastructure error.
            publish(done, dict(ok=False, job=job, error=f"{type(exc).__name__}: {exc}"))
            raise
        publish(done, reply)
        active.unlink()
        sync_dir(directory)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--queue", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--seed", type=int, choices=(0, 1, 2))
    p.add_argument("--scene", type=int, choices=SCENES)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--revision")
    args = p.parse_args()
    job = {k: v for k, v in vars(args).items() if k not in ("root", "socket", "queue") and v is not None}
    if args.queue is not None:
        if job:
            p.error("resident mode takes job arguments only from ready.json")
    else:
        if not {"out", "mode", "seed", "scene"} <= job.keys():
            p.error("need --queue or --out, --mode, --seed and --scene")
        output(job)
    cold_start = time.perf_counter()
    root = args.root.resolve(strict=True)
    sys.argv[1:] = []
    reg = registry(root)
    meta, t1 = resolve(root)
    require(t1 == reg["schedules"]["T1"], "catalog and recording schedules differ")
    code = Path(__file__).resolve().parent
    names = ("adaptive_tac_rollout", "adaptive_tac_scenes", "adaptive_tac_archive", "adaptive_client",
             "adaptive_sensors", "eval_tacmind", "tacmind_rollout", "tacmind_observer",
             "openvitac_transfer", "recog07_freeze_common", "recog07_freeze_dispatch",
             "recog07_freeze_rollout_io", "recog07_freeze_rollout_observer",
             "recog07_freeze_rollout_archive", "recog07_freeze_rollout_static")
    sources = {k: checksum(code / (k + ".py")) for k in names}
    print("TAC_PREFLIGHT", reg["source"], reg["schedules"], sources, flush=True)
    from benchmark.backends.gsmini.execution import load_app_launcher, simulation_app

    launcher_start = time.perf_counter()
    launcher = load_app_launcher()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    launcher.add_app_launcher_args(parser)
    opts = parser.parse_args(["--headless", "--device", "cuda:0", "--enable_cameras", "--kit_args",
                              "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"])
    with simulation_app(launcher(opts)) as app:
        print("TAC_STARTUP", dict(static_s=launcher_start-cold_start,
                                  launch_s=time.perf_counter()-launcher_start), flush=True)

        previous = {}

        def run(item):
            return execute(item, app, root, args.socket, reg, meta, sources, previous)

        if args.queue is None:
            run(job)
        else:
            queue(args.queue.absolute(), run)


if __name__ == "__main__":
    main()
