"""One nominal GSmini episode per controller claim, using the frozen passive observation hooks."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import hashlib
import shutil

import numpy as np

from adaptive_tac_archive import official, write_plans
from adaptive_tac_rollout import Episode, settings
from adaptive_tac_scenes import compare_reset
from four_policy.sim.contract import SCRIPTS, model_dir
from four_policy.sim.peer import finish
from four_policy.sim.recog_io import Runner
from four_policy.sim.runner import seal
from paper_nf.A.rollout import catalog
from recog07_freeze_rollout_archive import check_commands
from recog07_freeze_rollout_io import FRAME_BYTES, MAX_STEPS, encoded, publish, raw_arrays
from recog07_freeze_rollout_observer import Recorder, watch
from tacmind_rollout import PREFIX, checksum, read, require


def aligned(trace):
    """Give the historical prefix checker a view starting at native DP slot 1."""
    return dict(trace, predicted_chunks=trace["predicted_chunks"][:, 1:])


def controls(path, n, row, requests, layout):
    require(len(requests) == len(range(0, n, PREFIX)) and all(
            r["t"] == t and r["executed"] == min(PREFIX, n-t)
            for r, t in zip(requests, range(0, n, PREFIX))), "wrong Recog prefix clock")
    tr = read(path / "trace.json")
    geometry = compare_reset(layout, tr["reset"])
    require(geometry["matches"] and tr["steps"] == n and tr["goal"] == row["goal_status"]
            and len(read(path / "frames.json")) == n+1, "invalid reset, frames or goal")
    raw_arrays(path, n+1)
    with np.load(path / "trajectory.npz", allow_pickle=False) as f:
        z = dict(f)
    require(z["predicted_chunks"].shape == (len(requests), 16, 8)
            and bool(z["success"][-1]) == row["success"] and not z["success"][:-1].any(),
            "missing full blocks or conflicting goals")
    with np.load(path / "plans.npz", allow_pickle=False) as plans:
        np.testing.assert_array_equal(z["predicted_chunks"], plans["target"])
    check_commands(path, aligned(z), tr, row)
    return geometry


def execute(app, args, reg, metadata, sources, sock, path, ids, model):
    from benchmark.backends.gsmini import environment
    from benchmark.learning import evaluation_env, reporting
    from benchmark.learning.evaluation import evaluate
    from benchmark.scene.perturbations import EvalPerturbationSpec

    path.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(path.parent).free >= FRAME_BYTES*(MAX_STEPS+1) + (64 << 20),
            "insufficient storage for one full raw scene")
    layout = next(r for r in reg["scenes"] if r["scene"] == ids["scene"])
    require(layout["group"] == ids["group"], "incorrect scene group")
    schedule = reg["schedules"][ids["group"]]
    runner = Runner(sock, ids)
    gate, rec = Episode(path, runner), Recorder(path, runner)
    full = dict(ids, layout=layout, upstream=reg["source"], sources=sources,
                scenes_sha256=hashlib.sha256(encoded(reg)).hexdigest(), split_sha256=reg["split_sha256"])
    rec.info.update(full)
    meta = deepcopy(metadata)
    opts, run = settings(args.base, path, ids, meta, schedule, EvalPerturbationSpec(), runner)
    run.checkpoint = model_dir(args.root, ids) / "model.safetensors"
    try:
        with watch(gate, rec, meta, evaluation_env, environment, reporting):
            evaluate(app, opts, {}, run=run)
        require(gate.initialized and rec.started, "missing official reset or settled state")
    except BaseException as exc:
        rec.gap("execution", exc)
        raise
    finally:
        if gate.created:
            # Validate native output before any postprocessing. A failed archive never erases it.
            row = rec.passive("verdict", lambda: official(read(path / "results.json"), ids))
            if row is not None:
                rec.passive("terminal", publish, path / "terminal.json",
                            dict(ids, official_valid=True, **{k: row[k] for k in ("steps", "success", "reason")}))
            rec.passive("finalize", rec.close)
            rec.passive("plans", write_plans, path, runner.plans)
            rec.passive("worker", publish, path / "worker.json", model)
            geometry = None
            if row is not None:
                rec.passive("peer", finish, sock, ids, len(runner.plans))
                geometry = rec.passive("controls", controls, path, row["steps"], row, runner.requests, layout)
            receipt = seal(path, full, row, rec.gaps.values(), geometry=geometry)
    return receipt


@contextmanager
def renderer(args):
    # Same canonical upstream digest, training catalog and T1/T2 resolver as the prior 55 VT episodes.
    reg, meta = catalog(args.base)
    names = ("adaptive_tac_rollout", "adaptive_tac_scenes", "adaptive_tac_archive",
             "eval_tacmind", "paper_nf/A/rollout", "tacmind_rollout", "tacmind_observer",
             "recog07_freeze_rollout_io", "recog07_freeze_rollout_archive",
             "recog07_freeze_rollout_static", "recog07_freeze_rollout_observer")
    sources = {name: checksum(SCRIPTS / (name+".py")) for name in names}
    from benchmark.backends.gsmini.execution import load_app_launcher, simulation_app

    launcher = load_app_launcher()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    launcher.add_app_launcher_args(parser)
    opts = parser.parse_args(["--headless", "--device", "cuda:0", "--enable_cameras", "--kit_args",
                              "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"])
    with simulation_app(launcher(opts)) as app:
        yield lambda sock: partial(execute, app, args, reg, meta, sources, sock)
