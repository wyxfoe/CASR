"""Official clean51 pre_move, single native reset and 120/60 Hz VT control."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import shutil
import time
from zipfile import ZipFile

import numpy as np

from eval_fm_boundary import Observer
from eval_univtac_vt import arrays, official, packet, snapshot
from four_policy.sim.contract import UNI
from four_policy.sim.peer import finish
from four_policy.sim.runner import seal
from recog07_freeze_rollout_io import now, publish, sync_dir
from tacmind_rollout import checksum, read, receive, require, send
from uni_eval_protocol import CLEAN51
from univtac_data import EXEC, REV
from univtac_vt_data import RECIPE, executed, start
from univtac_vt_protocol import check_reply, implementations, indices


def plan(sock, history, case, t, weight):
    tic = time.perf_counter()
    request = packet(history, case, t)
    send(sock, **request)
    reply = receive(sock)
    ms = (time.perf_counter() - tic) * 1000
    block, prefix, touch = check_reply(request, reply, case, t, weight)
    record = dict(request, **{k: v for k, v in reply.items() if k != "key"},
                  worker_ms=ms, normalized_touch=touch)
    return block, prefix, record


def terminal_row(task, ids, n):
    # Preserve the native success -> early stop -> limit order, including on the last tick.
    # In the pinned clean51 release grasp_classify inherits BaseTask.check_early_stop == False.
    success = bool(task.eval_success)
    early = not success and bool(task.check_early_stop())
    if not (success or early or n == task.cfg.step_lim):
        return None
    return dict(ids, official_valid=True, success=success, steps=n,
                reason="success" if success else "early_stop" if early else "step_limit")


def trial(task, path, ids, sock, seen):
    import torch

    arm, scene = ids["method"], ids["scene"]
    case = f"{scene}_{arm}_tactile"
    task.cfg.save_dir = path / "native"
    task.mode = "eval"
    task.reset(seed=scene, instructions=seen)
    task.mean_steps = task.cfg.step_lim
    require(task.plan_success and task.take_action_cnt == 0 and not task.eval_success, "invalid native reset")
    tic = time.perf_counter()
    history, pending = deque(maxlen=2), deque()
    states, commands, blocks, rtt, compute = [], [], [], [], []
    files, clock = {}, []
    with ZipFile(path / "rgb.zip", "x", allowZip64=True) as archive:
        first, row = snapshot(task, archive, 0)
        publish(path / "reset.json", dict(row, choice=task.choice))
        history.extend((first, first))
        states.append(row)
        while task.take_action_cnt < task.cfg.step_lim:
            if not pending:
                t = len(commands)
                block, prefix, record = plan(sock, history, case, t, ids["checkpoint_sha256"])
                file = path / "requests" / f"{t:04d}.npz"
                arrays(file, **record)
                files[file.name] = checksum(file)
                clock.append(dict(t=t, rgb_indices=indices(arm, t), touch_indices=indices(arm, t),
                                  rng=int(record["rng"]), request_sha256=files[file.name]))
                blocks.append(block)
                pending.extend(prefix)
                rtt.append(record["worker_ms"])
                compute.append(float(record["compute_ms"]))
            action = pending.popleft().copy()
            ok, _ = task.take_action(torch.as_tensor(action, device=task.device), action_type="qpos", force=False)
            require(ok, "official controller error")
            commands.append(action)
            n = len(commands)
            try:
                inputs, row = snapshot(task, archive, n)
            finally:
                # Preserve a native terminal even if the last frame cannot be archived.
                terminal = terminal_row(task, ids, n)
                if terminal is not None:
                    publish(path / "terminal.json", terminal)
            history.append(inputs)
            states.append(row)
            require(task.take_action_cnt == n and states[-1]["physical"]-states[-2]["physical"] == 2,
                    "non-native execution cadence")
            if terminal is not None:
                break

    require(terminal["success"] == bool(states[-1]["success"]), "inconsistent terminal state")
    z = {k: np.stack([s[k] for s in states]) for k in states[0]}
    z.update(target=np.stack(commands), predicted=np.stack(blocks), worker_ms=np.asarray(rtt),
             compute_ms=np.asarray(compute), time=np.arange(len(states))/60)
    np.testing.assert_array_equal(z["target"], executed(z["predicted"], arm).reshape(-1, 8)[:n])
    arrays(path / "trajectory.npz", **z)
    for r in clock:
        r["executed"] = min(EXEC, n-r["t"])
    publish(path / "request_clock.json", clock)
    publish(path / "requests.json", files)
    result = dict(terminal, policy=arm + "_tactile", choice=task.choice,
                  goal="orange" if task.choice == "rough" else "green", prefix_start=start(arm),
                  contact_initialization="official pre_move", clock_hz=60, physical_hz=120,
                  replans=len(rtt), max_steps=300, checkpoint=ids["checkpoint_sha256"],
                  elapsed_s=time.perf_counter()-tic, force=False,
                  files={k: checksum(path / k) for k in ("trajectory.npz", "rgb.zip", "requests.json",
                          "request_clock.json", "reset.json", "claimed.json", "terminal.json")})
    publish(path / "result.json", result)
    publish(path / "controller.json", task.seal(path, result))
    task.clean_cache(result="success" if result["success"] else "failed")
    finish(sock, ids, len(blocks))
    return result


def execute(task, seen, upstream, sock, path, ids, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(path.parent).free > (1 << 30), "insufficient space for U1 evidence")
    path.mkdir(exist_ok=False)
    sync_dir(path.parent)
    try:
        (path / "requests").mkdir()
        publish(path / "worker.json", model)
        publish(path / "claimed.json", dict(ids, entered=now(), consumed=True, upstream=REV, config=CLEAN51,
                simulator=upstream, recipe=RECIPE, implementation=implementations(), no_retry=True))
        result = trial(Observer(task), path, ids, sock, seen)
    except BaseException as exc:
        row = read(path / "terminal.json") if (path / "terminal.json").is_file() else None
        seal(path, ids, row, [f"{type(exc).__name__}: {exc}"])
        raise
    return seal(path, ids, result, choice=result["choice"], goal=result["goal"])


@contextmanager
def renderer(args):
    from envs.utils.env_parser import create_task_env, load_task_config
    from isaaclab.app import AppLauncher

    require(Path.cwd() == (args.base / "uni51/UniVTAC").resolve(), "wrong UniVTAC root")
    upstream = official(Path.cwd())
    seen = read(Path("instructions") / (UNI + ".json"))["seen"]
    cfg, source = load_task_config("clean51")
    require(checksum(source) == CLEAN51, "changed clean51 configuration")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(parser)
    opts = parser.parse_args(["--headless", "--device", "cuda:0", "--kit_args",
                              "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"])
    opts.enable_cameras, opts.num_envs, opts.livestream = True, 1, 0
    app = AppLauncher(opts).app
    task = None
    try:
        env = create_task_env(UNI, cfg, source.stem, "eval", device=opts.device, save_dir=args.queue / "isaac")
        task = env.task
        require(task.cfg.decimation == 2 and abs(float(task.physics_dt)-1/120) < 1e-7
                and task.cfg.step_lim == 300 and env.timing.action_stride == 1, "incorrect physical timing")
        yield lambda sock: partial(execute, task, seen, upstream, sock)
    finally:
        if task is not None:
            task.close()
        app.close()
