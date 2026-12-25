"""Single-configuration clean51 client. Run only under the campaign supervisor."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

from campaign_shared import read_job
from casr_stdio import Channel
from eval_fm_boundary import Observer
from eval_univtac import checksum, read, receive, require, send, trial, write
from uni_eval_protocol import CLEAN51, OFFICIAL, TrialChannel, identity, implementation, match
from univtac_data import TASK, REV, SEEDS, EXEC, H


def check_fresh(dest):
    require(dest.is_dir() and not any((dest / name).exists() for name in ("plan.json", "complete.json"))
            and not any(dest.glob("88[0-9][0-9]_*")), "existing evidence, inspect before recovery")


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
    job = read_job(args.job)
    mode = job["mode"]
    archive = (dest / "source.sha256").read_text().strip()
    cfg, source = load_task_config("clean51")
    require(checksum(source) == CLEAN51 and args.device == "cuda:0", "unexpected simulator contract")
    seen = read(Path("instructions") / (TASK + ".json"))["seen"]
    code = implementation(job)
    peer = identity(job, archive, code)
    ch = Channel(os.dup(3), os.dup(4), timeout=2400)
    pkt = receive(ch)
    checks = pkt.pop("checks")
    match(pkt, peer)
    require(checks.shape == (3, 2) and np.isfinite(checks).all() and (checks >= 0).all(), "bad validation")
    ck = job["checkpoint_sha256"]
    plan = dict(job=job, task=TASK, upstream=REV, config=CLEAN51, seeds=SEEDS, train_seed=0,
                cases=[(s, mode) for s in SEEDS], weights={mode: ck}, preflight=checks, variant=job["variant"],
                scope="development clean51 from official pre_move", prefix_start={mode: 0},
                label="qpos at t+1", offset=1, clock=60, decimation=2, horizon=H, prefix=EXEC,
                step_lim=300, score="task.eval_success in task.take_action", argv=sys.argv,
                instruction=seen, archive=archive, implementation=code,
                simulator={k: checksum(Path(k)) for k in OFFICIAL})
    write(dest / "plan.json", plan)
    print("CHECK", TASK, job["job_id"], ck, checks.tolist(), flush=True)
    app = AppLauncher(args).app
    task = None
    try:
        env = create_task_env(TASK, cfg, source.stem, "eval", device=args.device, save_dir=dest / "isaac")
        task = env.task
        require(task.cfg.decimation == 2 and abs(float(task.physics_dt) - 1/120) < 1e-7
                and task.cfg.step_lim == 300 and env.timing.action_stride == 1, "incorrect action clock")
        results, receiver = {}, {}
        for scene in SEEDS:
            k = f"{scene}_{mode}"
            folder = dest / k
            obs = Observer(task)
            transport = TrialChannel(ch, job, scene)
            row = trial(obs, folder, mode, scene, transport, ck, seen)
            results[k] = row
            controller = obs.seal(folder, row)
            controller.update(job=job, scene=scene, inputs=transport.finish(row))
            write(folder / "controller.json", controller)
            receiver[k] = controller
            print("SEALED", job["job_id"], k, controller["inputs"], flush=True)
        send(ch)
        reply = receive(ch)
        packet_sha = reply.pop("packet_sha").tobytes().hex()
        calls = sum(r["replans"] for r in results.values())
        match(reply, dict(**peer, calls=calls))
        write(dest / "complete.json", dict(job=job, results=results, successes=sum(r["success"] for r in results.values()),
                                           episodes=len(results), calls_this_run=calls, plan=checksum(dest / "plan.json"),
                                           controller=receiver, inputs=packet_sha))
    finally:
        if task is not None:
            task.close()
        app.close()


if __name__ == "__main__":
    main()
