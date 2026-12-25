"""One authorized nominal Recog 07 scene per fresh simulator process."""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import sys
from types import SimpleNamespace
import uuid

import recog07_freeze_dispatch as dispatch
from recog07_freeze_common import SCENES, TASK, require
from recog07_freeze_rollout_archive import identity, seal
from recog07_freeze_rollout_io import FRAME_BYTES, MAX_STEPS, now, publish, sync_dir
from recog07_freeze_rollout_observer import Recorder, watch
from recog07_freeze_rollout_static import official_source, resolve
from recog07_freeze_worker_service import arguments, authorize, service, start_path, started
from tacmind_rollout import PREFIX


class Gate:
    """Do not sample a scene, initialize a robot, or create a scene directory during preflight."""
    def __init__(self, args, grant):
        self.a, self.grant, self.g = args, grant, identity(grant)
        self.folder = dispatch.result_dir(args.run, args.window, args.mode, args.scene)
        self.attempted = self.consumed = self.created = self.initialized = False
        self.available()

    def available(self):
        require(self.folder.resolve() == self.folder and not self.folder.exists()
                and not self.folder.is_symlink(), "refusing occupied or linked output")
        require(shutil.disk_usage(self.a.run).free >= (MAX_STEPS + 1) * FRAME_BYTES + (64 << 20),
                "insufficient space for scene")

    def unstarted(self, report):
        target = self.a.run / "rollout/attempts"
        target.mkdir(parents=True, exist_ok=True)
        publish(target / f"{self.g['grant_id']}-{uuid.uuid4().hex}.json",
                dict(**self.g, recorded=now(), consumed=self.consumed, report=report))

    def enter(self, seed, runner):
        a = self.a
        require(not self.attempted and type(seed) is int and seed == a.scene == self.g["scene_seed"]
                and runner.g == self.g and not runner.consumed, "duplicate or wrong episode")
        self.available()
        self.attempted = True
        grant = dispatch.consume(a.grant, a.run, a.window, a.mode, scene=seed,
                                 policy_sha256=self.g["policy_sha256"])
        self.consumed = True
        require(grant == self.grant, "grant changed after Worker startup")
        self.folder.mkdir(parents=True, exist_ok=False)
        self.created = True
        sync_dir(self.folder.parent)
        marker = start_path(a.run, grant)
        entry = dict(**self.g, consumed=True, entered=now(), pid=os.getpid(), host=grant["host"],
                     gpu=grant["gpu"], worker=runner.ready, start=str(marker.relative_to(a.run)),
                     start_sha256=started(a.run, grant, os.getpid()),
                     grant_sha256=os.environ["CASR_GRANT_SHA256"])
        publish(self.folder / "reset_entered.json", entry)
        runner.consumed = True
        print("RESET_ENTERED", entry, flush=True)

    def check_initialization(self, seed):
        require(self.created and self.consumed and not self.initialized and seed == self.a.scene,
                "unspent or duplicate official initialization")
        self.initialized = True


def settings(a, gate, runner, meta, schedule, perturbation):
    require(schedule["seeds"] == list(SCENES) and schedule["max_steps"] == MAX_STEPS
            and not perturbation.enabled and a.scene in SCENES, "wrong nominal schedule")
    plan = dict(schedule, seeds=[a.scene], seed_start=a.scene)
    opts = SimpleNamespace(**plan, device="cuda:0", policy_type="casr", video_mode="none",
                           perturbation=perturbation, output_dir=gate.folder)
    model = dispatch.result_dir(a.run, a.window, a.mode) / "policy.pt"
    report = dict(replan_every_steps=PREFIX, model=a.mode, window=a.window, train_seed=0,
                  checkpoint_sha256=gate.g["policy_sha256"], development_only=True)
    run = SimpleNamespace(task_metadata=meta, dataset=a.run.parent / "hdf5" / TASK, checkpoint=model,
                          saved_config={}, policy=lambda args, spec: (runner, report))
    return opts, run


def trial(app, gate, runner, rec, meta, schedule):
    from benchmark.backends.gsmini import environment
    from benchmark.learning import evaluation_env, reporting
    from benchmark.learning.evaluation import evaluate
    from benchmark.scene.perturbations import EvalPerturbationSpec

    opts, run = settings(gate.a, gate, runner, meta, schedule, EvalPerturbationSpec())
    with watch(gate, rec, meta, evaluation_env, environment, reporting):
        evaluate(app, opts, {}, run=run)


def execute(app, gate, meta, schedule):
    """Close the Worker and publish the immutable scene receipt before Kit shutdown."""
    rec = None
    receipt = None
    try:
        with service(gate.a, gate.grant) as runner:
            rec = Recorder(gate.folder, runner)
            trial(app, gate, runner, rec, meta, schedule)
    except BaseException as exc:
        if rec is not None:
            rec.gap("execution", exc)
        raise
    finally:
        if gate.created:
            rec.passive("finalize", rec.close)
            receipt = seal(gate.folder, gate.grant, rec.gaps.values())
            print("SCENE_RECEIPT", gate.folder, receipt, flush=True)
    require(receipt and receipt["archive_complete"] and not receipt["gaps"], "incomplete scene archive")


def main():
    a = arguments()
    grant = authorize(a)
    rollout = a.run / "rollout"
    require(rollout.resolve() == rollout, "linked rollout root")
    with (rollout / ".simulator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate = Gate(a, grant)
        root = a.run.parent
        print("OFFICIAL_SOURCE", official_source(root), flush=True)
        meta, schedule = resolve(root)
        from benchmark.backends.gsmini.execution import load_app_launcher, simulation_app

        # Do not expose user CLI flags or paths to the Kit command line.
        sys.argv[1:] = []
        launcher = load_app_launcher()
        parser = argparse.ArgumentParser(allow_abbrev=False)
        launcher.add_app_launcher_args(parser)
        opts = parser.parse_args(["--headless", "--device", "cuda:0", "--enable_cameras", "--kit_args",
                                  "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"])
        with simulation_app(launcher(opts)) as app:
            execute(app, gate, meta, schedule)


if __name__ == "__main__":
    main()
