"""Run the unmodified clean51 trial under the S3 campaign supervisor."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

from campaign_shared import digest
from casr_stdio import Channel
from eval_fm_boundary import Observer
from eval_univtac import checksum, read, receive, require, send, trial, write
from s3_eval_protocol import (INSTRUCTION, SIMULATOR, attempt_id, begin_scene, code_hashes,
                              deployed_job, peer_id)
from uni_eval_protocol import CLEAN51, OFFICIAL, TrialChannel, binary, match
from uni_eval_sim import check_fresh
from univtac_data import TASK, REV, SEEDS, EXEC, H


def run_trials(task, dest, ch, job, peer, seen, attempt):
    results, receiver = {}, {}
    mode, ck = job["mode"], job["checkpoint_sha256"]
    for scene in SEEDS:
        key = f"{scene}_{mode}"
        folder = dest / key
        begin_scene(ch, peer, job, scene, model=False)
        print("BEGIN_SCENE", job["job_id"], attempt, scene, ck, flush=True)
        obs = Observer(task)
        transport = TrialChannel(ch, job, scene)
        row = trial(obs, folder, mode, scene, transport, ck, seen)
        controller = obs.seal(folder, row)
        controller.update(job=job, scene=scene, attempt=attempt, inputs=transport.finish(row),
                          trace_sha256=row["files"]["trajectory.npz"])
        write(folder / "controller.json", controller)
        results[key], receiver[key] = row, controller
        print("SEALED", job["job_id"], key, controller["inputs"], flush=True)
    send(ch)
    reply = receive(ch)
    packet_sha = reply.pop("packet_sha").tobytes().hex()
    binary(packet_sha)
    calls = sum(r["replans"] for r in results.values())
    match(reply, dict(**peer, calls=calls))
    write(dest / "complete.json", dict(job=job, results=results, attempt=attempt,
          successes=sum(r["success"] for r in results.values()), episodes=len(results),
          calls_this_run=calls, plan=checksum(dest / "plan.json"), controller=receiver, inputs=packet_sha))


def main():
    from envs.utils.env_parser import create_task_env, load_task_config
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras, args.num_envs, args.livestream = True, 1, 0
    dest = args.out
    check_fresh(dest)
    job = deployed_job(args.job)
    mode, ck = job["mode"], job["checkpoint_sha256"]
    attempt = attempt_id(dest)
    archive = (dest / "source.sha256").read_text().strip()
    code = code_hashes(job)
    peer = peer_id(job, archive, code, attempt)
    cfg, source = load_task_config("clean51")
    seen = read(Path("instructions") / (TASK + ".json"))["seen"]
    simulator = {k: checksum(Path(k)) for k in OFFICIAL}
    require(checksum(source) == CLEAN51 and args.device == "cuda:0" and digest(simulator) == SIMULATOR
            and digest(seen) == INSTRUCTION, "unexpected simulator contract")
    ch = Channel(os.dup(3), os.dup(4), timeout=2400)
    pkt = receive(ch)
    checks = pkt.pop("checks")
    match(pkt, peer)
    require(checks.shape == (3, 2) and np.isfinite(checks).all() and (checks >= 0).all(), "bad validation")
    plan = dict(job=job, attempt=attempt, task=TASK, upstream=REV, config=CLEAN51, seeds=SEEDS, train_seed=0,
                cases=[(s, mode) for s in SEEDS], weights={mode: ck}, preflight=checks, variant=job["variant"],
                scope="development clean51 from official pre_move", prefix_start={mode: 0},
                label="qpos at t+1", offset=1, clock=60, decimation=2, horizon=H, prefix=EXEC,
                step_lim=300, score="task.eval_success in task.take_action", argv=sys.argv,
                instruction=seen, archive=archive, implementation=code, simulator=simulator)
    write(dest / "plan.json", plan)
    print("CHECK", TASK, job["job_id"], ck, checks.tolist(), flush=True)
    app = AppLauncher(args).app
    task = None
    try:
        env = create_task_env(TASK, cfg, source.stem, "eval", device=args.device, save_dir=dest / "isaac")
        task = env.task
        require(task.cfg.decimation == 2 and abs(float(task.physics_dt) - 1/120) < 1e-7
                and task.cfg.step_lim == 300 and env.timing.action_stride == 1, "incorrect action clock")
        run_trials(task, dest, ch, job, peer, seen, attempt)
    finally:
        if task is not None:
            task.close()
        app.close()


if __name__ == "__main__":
    main()
