"""Passive capture at existing native control boundaries, including the pre-reset terminal state."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from copy import deepcopy
import os
from unittest.mock import patch

import numpy as np

from recog07_freeze_common import require
from recog07_freeze_rollout_archive import OBJECTS, SCENE_KEYS
from recog07_freeze_rollout_io import RawWriter, SHAPES, atomic_file, encoded, publish
from tacmind_observer import array, images, position
from tacmind_rollout import PREFIX


def sample(env, i):
    """Same force convention as tacmind_observer, oldest to newest within a control interval."""
    state = position(env, SCENE_KEYS, "bowl")
    state["sim_step"] = int(env.common_step_counter)
    state["actual_opening_m"] = state["joints"][7:].sum()
    for key, suffix in (("gel", "contact"), ("case", "case_contact")):
        sides = [env.scene[f"gsmini_{s}_{suffix}"].data for s in ("left", "right")]
        state[key + "_force_w"] = np.stack(
            [array(x.force_matrix_w_history[0]).sum(1)[::-1] for x in sides], axis=1)
        state[key + "_net_w"] = np.stack(
            [array(x.net_forces_w_history[0]).sum(1)[::-1] for x in sides], axis=1)
    if i:
        for key, term in (("arm_processed", "arm_action"), ("finger_processed", "gripper_action")):
            state[key] = array(env.action_manager.get_term(term).processed_actions[0])
    return state


def metadata(env, task, meta):
    from benchmark.catalog import candidate_names
    from benchmark.backends.gsmini.environment import environment_contract
    from benchmark.tasks.success import success_contract
    from benchmark.learning.provenance import matching_recordings

    suite = meta["suite"]
    names = list(candidate_names(task))
    keys = ["object" if n == task["obj_of_interest"][0] else n for n in names]
    require(tuple(names) == OBJECTS and tuple(keys) == SCENE_KEYS and task["targets"][0] == "bowl",
            "wrong scene layout")
    cfg = environment_contract(env, task, suite=suite)
    filters = [list(env.scene[f"gsmini_{s}_{suffix}"].cfg.filter_prim_paths_expr)
               for s in ("left", "right") for suffix in ("contact", "case_contact")]
    require(all(f == filters[0] for f in filters), "inconsistent contact sensor indexing")
    return dict(dt=env.step_dt, decimation=env.cfg.decimation, physics_dt=env.cfg.sim.dt,
                contract=cfg, alignment=matching_recordings(meta["selected_recording_versions"], cfg),
                score=success_contract(task, suite=suite), object_names=names, scene_keys=keys,
                destination="bowl", joint_names=list(env.scene["robot"].joint_names), quaternion="wxyz",
                units="m rad s N", filters=filters[0], simulation_device=str(env.device), shapes=SHAPES)


class Recorder:
    def __init__(self, folder, runner):
        self.folder, self.runner = folder, runner
        self.info = dict(runner.g)
        self.states, self.commands, self.goals = [], [], []
        self.gaps = {}
        self.started = self.terminal = False
        self.terms = []
        self.raw = self.journal = None

    def gap(self, label, exc):
        if label not in self.gaps:
            self.gaps[label] = f"{label}: {type(exc).__name__}: {exc}"
            print("ARCHIVE_GAP", self.gaps[label], flush=True)

    def passive(self, label, fn, *args, **kwargs):
        # Recording cannot turn an official failure into a missing score.
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            self.gap(label, exc)

    def event(self, kind, t, **data):
        if self.journal is not None:
            self.journal.write(encoded(dict(kind=kind, t=t, **data)))
            self.journal.flush()
            if kind == "goal" and t % PREFIX == 0:
                os.fsync(self.journal.fileno())

    def initialized(self, env, task, meta):
        self.raw = self.passive("raw open", RawWriter, self.folder)
        self.journal = self.passive("journal open", (self.folder / "events.jsonl").open, "xb")
        self.info["reset"] = self.passive("reset", position, env, SCENE_KEYS, "bowl")
        self.info.update(self.passive("metadata", metadata, env, task, meta) or {})
        self.passive("journal", self.event, "initialized", 0, metadata=self.info)

    def settled(self, env):
        self.started = True
        self.info.update(first_counter=int(env.common_step_counter),
                         initial=position(env, SCENE_KEYS, "bowl"),
                         arm_limits=array(env.action_manager.get_term("arm_action").position_limits[0]))
        self.passive("reset.json", publish, self.folder / "reset.json", self.info)
        self.capture(env, 0)

    def capture(self, env, i, last=False):
        state = self.passive("state", sample, env, i)
        if state is not None:
            self.states.append(state)
        frame = None
        if self.raw is not None:
            try:
                self.raw.append(i, int(env.common_step_counter), dict(images(env, last)))
                frame = self.raw.frames[-1]
            except Exception as exc:
                self.gap("raw", exc)
        self.passive("journal", self.event, "boundary", i, state=state, frame=frame, pre_reset=last)

    def before_reset(self, env):
        self.terminal = True
        self.capture(env, len(self.goals) + 1, last=True)
        manager = env.termination_manager
        self.terms = [k for k, v in zip(manager.active_terms, manager._term_dones[0].tolist()) if v]

    def command(self, target, applied, action):
        t = self.runner.step - 1
        row = np.stack([array(x[0]) for x in (target, applied, action)])
        self.commands.append(row)
        if t % PREFIX == 0:
            self.passive("journal", self.event, "prediction", t, request=self.runner.requests[-1],
                         chunk=self.runner.chunks[-1])
        self.passive("journal", self.event, "command", t, raw_applied_controller=row)

    def scored(self, env, goal):
        self.goals.append(deepcopy(goal))
        t = len(self.goals)
        self.runner.requests[-1]["executed"] += 1
        if not self.terminal:
            self.capture(env, t)
        self.passive("journal", self.event, "goal", t, goal=goal)
        if goal["success"] or self.terminal:
            self.runner.finished = True

    def trajectory(self):
        arrays = {}
        if self.states:
            arrays.update({k: np.stack([s[k] for s in self.states]) for k in self.states[0]})
            arrays["time"] = (arrays["sim_step"] - self.info["first_counter"]) * .05
            for k in ("arm_processed", "finger_processed"):
                if len(self.states) > 1:
                    arrays[k] = np.stack([s[k] for s in self.states[1:]])
        if self.commands:
            raw, applied, control = np.stack(self.commands).transpose(1, 0, 2)
            arrays.update(raw_targets=raw, applied_targets=applied, controller_command=control)
        if self.runner.chunks:
            arrays["predicted_chunks"] = np.stack(self.runner.chunks)
        arrays["success"] = np.asarray([x["success"] for x in self.goals], dtype=bool)
        with atomic_file(self.folder / "trajectory.npz") as f:
            np.savez_compressed(f, **arrays)

    def close(self):
        self.runner.finished = True
        if self.journal is not None:
            self.passive("journal sync", os.fsync, self.journal.fileno())
            self.passive("journal close", self.journal.close)
        n = len(self.goals)
        if self.raw is not None:
            self.passive("raw close", self.raw.close)
            self.passive("frames.json", publish, self.folder / "frames.json",
                         self.raw.index(self.info["scene_seed"], n))
        self.passive("requests.json", publish, self.folder / "requests.json", self.runner.requests)
        self.passive("goals.json", publish, self.folder / "goals.json", self.goals)
        self.passive("trajectory.npz", self.trajectory)
        trace = dict(**self.info, steps=n, pre_reset=self.terminal, terms=self.terms,
                     goal=self.goals[-1] if n else None)
        self.passive("trace.json", publish, self.folder / "trace.json", trace)


@contextmanager
def watch(gate, rec, meta, ee, environment, reporting):
    """Intercept once at episode entry, ahead of stage creation, reset sampling and settling."""
    session = ee.PolicyEvaluationSession
    original, initialize, start = session.episode, environment.initialize_task_environment, session.start_monitor
    apply, score, write = ee.set_policy_action, ee.policy_goal_after_step, reporting.write_json

    @contextmanager
    def episode(instance, seed):
        gate.enter(seed, rec.runner)
        with original(instance, seed) as (env, action):
            reset = env._reset_idx

            def intercept(ids):
                if len(ids) and rec.started and not rec.terminal:
                    rec.passive("pre-reset", rec.before_reset, env)
                return reset(ids)

            with patch.object(env, "_reset_idx", intercept):
                yield env, action

    def init(resources, env, seed, *, task):
        gate.check_initialization(seed)
        result = initialize(resources, env, seed, task=task)
        rec.passive("initialize", rec.initialized, env, task, meta)
        return result

    def settled(instance, env, max_steps):
        result = start(instance, env, max_steps)
        rec.passive("settled", rec.settled, env)
        return result

    def command(target, action, arm):
        applied = apply(target, action, arm)
        rec.passive("command", rec.command, target, applied, action)
        return applied

    def scored(env, monitor, *, extra_environment):
        goal = score(env, monitor, extra_environment=extra_environment)
        rec.passive("score", rec.scored, env, goal)
        return goal

    def report(path, data):
        # Native reporting also publishes on setup errors. Keep such reports off unspent keys.
        if not gate.created:
            return gate.unstarted(data)
        return write(path, data)

    with ExitStack() as stack:
        for obj, key, fn in ((session, "episode", episode), (environment, "initialize_task_environment", init),
                             (session, "start_monitor", settled), (ee, "set_policy_action", command),
                             (ee, "policy_goal_after_step", scored), (reporting, "write_json", report)):
            stack.enter_context(patch.object(obj, key, fn))
        yield
