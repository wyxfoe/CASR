"""U1 clean51 adapter. Use the existing IsaacLab 5.1 environment for dispatch.

Single episode: --root UNI --socket SOCK --out NEW --mode Full --seed 0 --scene 8801
Persistent: --root UNI --socket SOCK --queue DIR. Dispatch an atomic ready.json with
mode, seed, scene and absolute out. Remove done.json after ingestion. STOP between
episodes. A failed active.json is deliberately left for the central reconciler.
--check only fingerprints the upstream source tree and never imports IsaacLab.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time
import traceback
from zipfile import ZipFile

import numpy as np

from adaptive_lab_archive import (CHANNELS, GOALS, HZ, LIMIT, MODES, PACKED, TASK,
                                  checked_packet, hashes, identity, inputs, key, prediction,
                                  publish, save_trace)
from eval_fm_boundary import Observer
from eval_univtac_vt import official, png
from tacmind_rollout import checksum, read, require
from univtac_data import CAMERAS, EXEC, H, REV, TACTILE, TASK as NATIVE_TASK


SIM_FILES = ("adaptive_lab_sim", "adaptive_lab_archive", "adaptive_sensors", "adaptive_client",
             "eval_fm_boundary", "eval_univtac", "eval_univtac_vt", "univtac_data",
             "univtac_vt_data", "univtac_vt_protocol", "tacmind_rollout", "uni_eval_protocol",
             "fm_vision_probe", "campaign_shared", "casr_stdio", "openvitac_transfer")


def clock_sources(root):
    """Also record the code providing camera sample times, timing and native playback."""
    lab = "../IsaacLab/source/isaaclab/isaaclab/"
    return hashes(root, ("envs/utils/env_parser.py", "envs/utils/data.py", "envs/sensors/camera.py",
                         lab + "sensors/sensor_base.py", lab + "sensors/camera/tiled_camera.py",
                         lab + "app/app_launcher.py"))


def snapshot(task, archive, t):
    """One policy observation per boundary. Observer also captures the PD readback."""
    def cpu(x):
        return x.detach().cpu().numpy().copy()

    obs = task._get_observations()
    frames = ([cpu(obs["observation"][k]["rgb"]) for k in CAMERAS] +
              [cpu(obs["tactile"][k]["rgb_marker"]) for k in TACTILE])
    q = cpu(obs["embodiment"]["joint"])
    packet = inputs(q, frames)
    cameras = task._camera_manager.cameras
    row = dict(physical=int(task._physics_step_count), render_physical=int(task._last_render_physics_step),
               camera_frame=[int(cameras[k].frame.item()) for k in CAMERAS],
               camera_timestamp=[float(cameras[k]._timestamp_last_update.item()) for k in CAMERAS],
               wall_ns=time.time_ns(), native_step=int(obs["step"]), q=q,
               ee=cpu(obs["embodiment"]["ee"]), item=cpu(obs["actor"][task.choice + "_prism"]),
               green=cpu(obs["actor"]["green_pad"]), orange=cpu(obs["actor"]["orange_pad"]),
               success=bool(task.check_success()))
    for name, frame in zip(CHANNELS, frames, strict=True):
        archive.writestr(f"{t:04d}/{name}.png", png(frame))
    return packet, row


def request(client, t, history, pack_history):
    start = time.perf_counter()
    packed, audit = checked_packet(history, t, pack_history)
    sent = time.perf_counter()
    reply = client.plan(t, packed)
    end = time.perf_counter()
    return dict(**audit, **prediction(reply), pack_ms=1000*(sent-start),
                worker_ms=1000*(end-start), client_ms=1000*(end-sent))


def terminal(task, n, peer, folder):
    success = bool(task.eval_success)
    early = not success and bool(task.check_early_stop())
    if not success and not early and n < LIMIT:
        return None
    reason = "success" if success else "early_stop" if early else "step_limit"
    receipt = dict(**peer, success=success, steps=n, reason=reason,
                   physical=int(task._physics_step_count), wall_ns=time.time_ns())
    # A genuine terminal outcome must survive even a failed final image/video write.
    publish(folder / "official.json", receipt)
    return receipt


def trial(task, folder, peer, seen, client, pack_history, as_tensor):
    """Match eval_univtac.trial's pre_move, qpos, prefix consumption and stop order."""
    task.cfg.save_dir = folder / "native"
    task.mode = "eval"
    tic = time.perf_counter()
    task.reset(seed=peer["scene"], instructions=seen)
    task.mean_steps = task.cfg.step_lim
    require(task.plan_success and task.take_action_cnt == 0 and not task.eval_success and
            task.choice in GOALS and task.cfg.step_lim == LIMIT, "invalid native reset")
    start = time.perf_counter()
    history, pending = deque(maxlen=32), deque()
    states, commands, plans = [], [], []
    with ZipFile(folder / "rgb.zip", "x", allowZip64=True) as archive:
        first, row = snapshot(task, archive, 0)
        publish(folder / "reset.json", dict(row, choice=task.choice, scene=peer["scene"],
                                           reset_s=start-tic))
        history.append(first)
        states.append(row)
        while True:
            if not pending:
                plan = request(client, len(commands), history, pack_history)
                plans.append(plan)
                pending.extend(plan["predicted"][:EXEC])
            action = pending.popleft().copy()
            ok, _ = task.take_action(as_tensor(action, device=task.device),
                                     action_type="qpos", force=False)
            commands.append(action)
            n = len(commands)
            outcome = terminal(task, n, peer, folder)
            require(ok and task.take_action_cnt == n, "controller action mismatch")
            packet, row = snapshot(task, archive, n)
            history.append(packet)
            require(row["physical"] - states[-1]["physical"] == 2, "non-native cadence")
            states.append(row)
            if outcome is not None:
                break
    elapsed = time.perf_counter() - start
    require(outcome["success"] == row["success"] and not any(r["success"] for r in states[:-1]),
            "inconsistent task.eval_success")
    save_trace(folder, states, commands, plans)
    result = dict(task=NATIVE_TASK, policy=peer["mode"], train_seed=peer["seed"], scene=peer["scene"],
                  checkpoint=peer["checkpoint_sha256"], choice=task.choice, goal=GOALS[task.choice],
                  success=outcome["success"], reason=outcome["reason"], steps=n, replans=len(plans),
                  prefix_start=0, clock_hz=HZ, physical_hz=2*HZ, max_steps=LIMIT, force=False,
                  contact_initialization="official pre_move", elapsed_s=elapsed, reset_s=start-tic,
                  files=hashes(folder, ("claimed.json", "worker.json", "reset.json", "official.json",
                                        "trajectory.npz", "rgb.zip")))
    publish(folder / "result.json", result)
    controller = task.seal(folder, result)
    publish(folder / "controller.json", controller)
    task.clean_cache(result="success" if result["success"] else "failed")
    files = dict(result["files"])
    files.update(hashes(folder, ("result.json", "controller.json", "controller.npz",
                                 "native/metadata.json")))
    for path in sorted((folder / "native/video").glob("*.mp4")):
        files[str(path.relative_to(folder))] = checksum(path)
    done = dict(**outcome, choice=result["choice"], goal=result["goal"], replans=len(plans),
                elapsed_s=elapsed, reset_s=start-tic, hashes=files)
    publish(folder / "completed.json", done)
    print("RESULT", TASK, peer["mode"], peer["seed"], peer["scene"], outcome["reason"], n, flush=True)
    return done


def dispatch(job, session, connect, execute):
    """Reserve this exact output once, then verify the actual worker before resetting."""
    k = key(job)
    folder = Path(job["out"])
    require(folder.is_absolute(), "queue out must be absolute")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish(folder / "claimed.json", dict(**k, session=session, claimed_ns=time.time_ns()))
    try:
        with connect() as client:
            reply = client.reset(TASK, k["mode"], k["seed"], k["scene"])
            peer = identity(job, reply)
            publish(folder / "worker.json", peer)
            return execute(folder, peer, client)
    except BaseException:
        publish(folder / "infrastructure.json", dict(**k, wall_ns=time.time_ns(),
                official=(folder / "official.json").exists(), traceback=traceback.format_exc()))
        raise


def consume(queue, handler):
    """The coordinator is the only writer of ready.json and consumer of done.json."""
    ready, active, done = (queue / f"{k}.json" for k in ("ready", "active", "done"))
    require(not active.exists(), "unreconciled active.json")
    seen = set()
    print("QUEUE_READY", flush=True)
    while not (queue / "STOP").exists():
        if done.exists() or not ready.exists():
            time.sleep(.2)
            continue
        ready.rename(active)
        job = read(active)
        signature = tuple(key(job).values())
        require(signature not in seen, "duplicate development key in this session")
        seen.add(signature)
        result = handler(job)
        publish(done, dict(**result, out=job["out"], completed_sha256=checksum(
            Path(job["out"]) / "completed.json")))
        active.unlink()


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="pinned UniVTAC tree")
    p.add_argument("--check", action="store_true", help="CPU-only release fingerprint")
    p.add_argument("--socket", type=Path)
    p.add_argument("--queue", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--seed", type=int)
    p.add_argument("--scene", type=int)
    return p


def main():
    p = parser()
    options, _ = p.parse_known_args()
    root = options.root.resolve()
    upstream = official(root)
    clocks = clock_sources(root)
    if options.check:
        p.parse_args()
        print(json.dumps(dict(upstream=REV, files=upstream, clock_sources=clocks, scripts=SIM_FILES), indent=2))
        return
    require(options.socket is not None, "private --socket required")
    socket = str(options.socket.absolute())
    if options.queue is None:
        require(options.out is not None, "single episode requires --out")
        job = dict(**key(vars(options)), out=str(options.out.absolute()))
        require(not options.out.exists(), "episode previously claimed")
        work = options.out.absolute().parent
    else:
        require(all(v is None for v in (options.out, options.mode, options.seed, options.scene)),
                "queue dispatch uses per-job out, mode, seed and scene")
        work = options.queue.absolute()
        require(not (work/"active.json").exists(), "unreconciled active.json")
        if (work/"STOP").exists():
            return
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chdir(root)
    sys.path.insert(1, str(root))
    from envs.utils.env_parser import create_task_env, load_task_config
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.enable_cameras, args.num_envs, args.livestream = True, 1, 0
    cfg, source = load_task_config("clean51")
    require(source.resolve() == root / "task_config/clean51.yml" and args.device == "cuda:0",
            "unexpected clean51 release or device")
    seen = read(root / "instructions/grasp_classify.json")["seen"]
    start_ns = time.time_ns()
    runtime = work / f"isaac_{start_ns}"
    runtime.mkdir()
    start = time.perf_counter()
    app = AppLauncher(args).app
    task = None
    try:
        import cv2
        import torch
        from adaptive_client import Client
        from adaptive_sensors import pack_history

        cv2.setNumThreads(1)
        env = create_task_env(NATIVE_TASK, cfg, source.stem, "eval", device=args.device, save_dir=runtime)
        task = env.task
        require(task.cfg.decimation == 2 and abs(float(task.physics_dt)-1/120) < 1e-7 and
                task.cfg.step_lim == LIMIT and env.timing.action_stride == 1 and
                env.timing.control_hz == HZ and EXEC == 8 and H == 16, "wrong action clock")
        session = dict(start_ns=start_ns, startup_s=time.perf_counter()-start, upstream=REV,
                       simulator=upstream, cv2=cv2.__version__, numpy=np.__version__, torch=torch.__version__,
                       implementation=hashes(Path(__file__).parent, [f + ".py" for f in SIM_FILES]),
                       clock_sources=clocks, sensor_clock="render_physical at forced tactile update",
                       camera_clock="SensorBase._timestamp_last_update at policy observation",
                       state_units="rad x 7, first finger m / 0.04 clipped to [0, 1]",
                       target_units="rad x 7, first finger m", physics_paused_during_plan=True,
                       revision=os.environ.get("CASR_GIT_REVISION"), horizon=H, prefix=EXEC, offset=1,
                       clock_hz=HZ, decimation=2, step_lim=LIMIT, input_sha256_order=PACKED,
                       instruction=seen, gate_order=["gf", "gq", "gh"], mode="eval")
        publish(runtime / "session.json", session)

        def execute(folder, peer, client):
            return trial(Observer(task), folder, peer, seen, client, pack_history, torch.as_tensor)

        def run(item):
            return dispatch(item, session, lambda: Client(socket), execute)

        if options.queue is None:
            run(job)
        else:
            consume(work, run)
    finally:
        if task is not None:
            task.close()
        app.close()


if __name__ == "__main__":
    main()
