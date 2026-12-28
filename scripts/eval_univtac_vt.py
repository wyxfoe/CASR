"""Clean51 production loop. One exclusive directory claims a case immediately before its only reset."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import sys
import time
import traceback
from zipfile import ZipFile

import numpy as np

from casr_stdio import Channel
from eval_fm_boundary import Observer
from openvitac_transfer import receive, send
from tacmind_rollout import checksum, read, require
from uni_eval_protocol import CLEAN51, OFFICIAL, match
from univtac_data import CAMERAS, TACTILE, TASK, SEEDS, REV, EXEC, H
from univtac_vt_data import ARMS, RECIPE, executed, resize, save, start
from univtac_vt_protocol import (CASES, cases_for, check_packet, check_reply, implementations,
                                key, peer)

# Same files as the original S3 deployment. A config or source mismatch is caught before reset.
OFFICIAL_DIGESTS = (
    "8fa90936310ff445a72eb716a53d68d88a4f6d272c4d684110f468cefcfcf500",
    "5cb9be6b19b42bf3be8d1584ca06b21cb6b0a39db3b3937189f6f2058f52b598",
    "b7bae40c26f92819305f307c02a52a90a8a7f4bf4521b3d1611995a164e1f19a",
    "ec052172f09385aeb5ae0af562375f8b9347beb38c96452493e80bba2650bfb9",
    "19117dfaab4415f8e2701d7d7a9edff1b6122f1b9b11307bc6ae77c49cf99d96",
    "9cc03b85642c36c801ff9683e94b8ccc3fbef1178761338974b433dacc78ef75",
)


def official(root):
    expected = dict(zip(OFFICIAL, OFFICIAL_DIGESTS, strict=True))
    expected["instructions/grasp_classify.json"] = "39138ceed45afb2830d7d4c7d4fb206f3b655f60e5a6cde5efcff5e38d1c5fcc"
    expected["task_config/clean51.yml"] = CLEAN51
    require(all(checksum(root / k) == h for k, h in expected.items()), "official clean51 release mismatch")
    return expected


def packet(history, case, t):
    """Only measured current/previous inputs. No label, future or actor information."""
    n = start(CASES[case][1]) + 1
    raw, images = zip(*list(history)[-n:])
    d = dict(key=key(case, t), raw=np.stack(raw), images=np.stack(images))
    check_packet(d, case, t)
    return d


def png(image):
    import cv2
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
    require(ok, "failed to encode lossless frame")
    return buf.tobytes()


def snapshot(task, archive, t):
    def cpu(tensor):
        return tensor.detach().cpu().numpy().copy()

    obs = task._get_observations()  # Exactly once per control boundary, as in eval_univtac.
    images = ([cpu(obs["observation"][k]["rgb"]) for k in CAMERAS] +
              [cpu(obs["tactile"][k]["rgb_marker"]) for k in TACTILE])
    q = cpu(obs["embodiment"]["joint"])
    require(q.shape == (9,) and np.isfinite(q).all(), "invalid measured joints")
    inputs = q[:8].astype(np.float32), resize(images)
    for name, frame in zip(CAMERAS + TACTILE, images):
        archive.writestr(f"{t:04d}/{name}.png", png(frame))
    # The following measurements are reserved for scoring and physical audit.
    return inputs, dict(physical=int(task._physics_step_count), q=q, ee=cpu(obs["embodiment"]["ee"]),
                        item=cpu(obs["actor"][task.choice + "_prism"]), orange=cpu(obs["actor"]["orange_pad"]),
                        green=cpu(obs["actor"]["green_pad"]), success=bool(task.check_success()))


def claim(folder, case, weight, session):
    require(folder.name == case and case in CASES, "wrong case directory")
    folder.mkdir(exist_ok=False)
    save(folder / "claimed.json", dict(case=case, checkpoint=weight, session=session,
                                     time_ns=time.time_ns(), no_retry=True))
    (folder / "requests").mkdir()


def arrays(path, **kwargs):
    with path.open("xb") as f:
        np.savez_compressed(f, **kwargs)


def trial(task, folder, case, ch, weight, seen):
    import torch
    scene, arm = CASES[case]
    task.cfg.save_dir = folder / "native"
    task.mode = "eval"
    task.reset(seed=scene, instructions=seen)
    task.mean_steps = task.cfg.step_lim
    require(task.plan_success and task.take_action_cnt == 0 and not task.eval_success, "invalid native reset")
    start_clock = time.perf_counter()
    history, pending = deque(maxlen=2), deque()
    states, commands, blocks, rtt, compute, recorded = [], [], [], [], [], {}
    early = False
    print("START", case, task.choice, weight, flush=True)
    with ZipFile(folder / "rgb.zip", "x", allowZip64=True) as archive:
        first, row = snapshot(task, archive, 0)
        save(folder / "reset.json", dict(row, choice=task.choice))
        history.extend((first, first))
        states.append(row)
        while task.take_action_cnt < task.cfg.step_lim:
            if not pending:
                t = len(commands)
                tic = time.perf_counter()
                d = packet(history, case, t)
                send(ch, **d)
                answer = receive(ch)
                ms = (time.perf_counter() - tic)*1000
                y, prefix, markers = check_reply(d, answer, case, t, weight)
                path = folder / "requests" / f"{t:04d}.npz"
                arrays(path, **d, **{k: v for k, v in answer.items() if k != "key"},
                       worker_ms=ms, normalized_touch=markers)
                recorded[path.name] = checksum(path)
                pending.extend(prefix)
                blocks.append(y)
                rtt.append(ms)
                compute.append(float(answer["compute_ms"]))
            action = pending.popleft().copy()
            ok, _ = task.take_action(torch.as_tensor(action, device=task.device), action_type="qpos", force=False)
            require(ok, "official controller error")
            commands.append(action)
            inputs, row = snapshot(task, archive, len(commands))
            history.append(inputs)
            states.append(row)
            require(task.take_action_cnt == len(commands)
                    and states[-1]["physical"]-states[-2]["physical"] == 2, "non-native execution cadence")
            if task.eval_success:
                break
            if task.check_early_stop():
                early = True
                break

    success = bool(task.eval_success)
    seconds = time.perf_counter() - start_clock
    reason = "success" if success else "early_stop" if early else "step_limit"
    require(success == bool(states[-1]["success"]) and (success or early or len(commands) == 300),
            "invalid termination state")
    z = {k: np.stack([s[k] for s in states]) for k in states[0]}
    z.update(target=np.stack(commands), predicted=np.stack(blocks), worker_ms=np.asarray(rtt),
             compute_ms=np.asarray(compute), time=np.arange(len(states))/60)
    np.testing.assert_array_equal(z["target"], executed(z["predicted"], arm).reshape(-1, 8)[:len(commands)])
    arrays(folder / "trajectory.npz", **z)
    save(folder / "requests.json", recorded)
    result = dict(task=TASK, policy=arm+"_tactile", train_seed=0, scene=scene, choice=task.choice,
                  goal="orange" if task.choice == "rough" else "green", prefix_start=start(arm),
                  contact_initialization="official pre_move", success=success, reason=reason,
                  clock_hz=60, physical_hz=120, steps=len(commands), replans=len(rtt), max_steps=300,
                  checkpoint=weight, elapsed_s=seconds, force=False,
                  files={k: checksum(folder / k) for k in ("trajectory.npz", "rgb.zip", "requests.json",
                                                           "reset.json", "claimed.json")})
    save(folder / "result.json", result)
    receipt = task.seal(folder, result)
    save(folder / "controller.json", receipt)
    task.clean_cache(result="success" if success else "failed")
    end = dict(end=np.array([ARMS.index(arm), scene, len(rtt)], "i8"))
    send(ch, **end)
    match(receive(ch), end)
    print("RESULT", case, success, reason, len(commands), len(blocks), flush=True)
    return result


def fresh(root, cases):
    for case in cases:
        path = root / case
        require(case in CASES and not path.exists() and not path.is_symlink(), "case already claimed: " + case)


def main():
    from envs.utils.env_parser import create_task_env, load_task_config
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="one fixed ledger root for all ten cases")
    p.add_argument("--archive", required=True)
    p.add_argument("--cases", nargs="+", required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.enable_cameras, args.num_envs, args.livestream = True, 1, 0
    cases = cases_for(args.cases)
    root = args.out.resolve()
    fresh(root, cases)
    cfg, source = load_task_config("clean51")
    require(checksum(source) == CLEAN51 and args.device == "cuda:0", "changed clean51 settings")
    seen = read(Path("instructions") / (TASK + ".json"))["seen"]
    upstream = official(Path.cwd())
    peer_id = peer(args.archive, cases)
    ch = Channel(os.dup(3), os.dup(4), timeout=2400)
    d = receive(ch)
    weights, checks = d.pop("weights"), d.pop("checks")
    arms = [a for a in ARMS if any(CASES[k][1] == a for k in cases)]
    match(d, dict(**peer_id, modes=np.array([ARMS.index(a) for a in arms], "i8")))
    require(weights.shape == (len(arms), 32) and weights.dtype == np.uint8 and
            checks.shape == (len(arms), 3) and np.isfinite(checks).all(), "invalid preflight")
    weights = {a: w.tobytes().hex() for a, w in zip(arms, weights)}
    session = str(time.time_ns())
    folder = root / "sessions" / session
    folder.mkdir(parents=True, exist_ok=False)
    plan = dict(task=TASK, upstream=REV, config=CLEAN51, seeds=SEEDS, train_seed=0, cases=cases,
                weights=weights, preflight=checks, recipe=RECIPE, argv=sys.argv, horizon=H, prefix=EXEC,
                clock=60, decimation=2, step_lim=300, score="official task.eval_success",
                instruction=seen, archive=args.archive, implementation=implementations(), simulator=upstream)
    save(folder / "plan.json", plan)
    print("CHECK", TASK, session, cases, weights, checks.tolist(), flush=True)
    app = AppLauncher(args).app
    task = None
    try:
        env = create_task_env(TASK, cfg, source.stem, "eval", device=args.device, save_dir=folder / "isaac")
        task = env.task
        require(task.cfg.decimation == 2 and abs(float(task.physics_dt)-1/120) < 1e-7 and
                task.cfg.step_lim == 300 and env.timing.action_stride == 1, "incorrect physical timing")
        results = {}
        for case in cases:
            dest = root / case
            weight = weights[CASES[case][1]]
            claim(dest, case, weight, session)
            try:
                results[case] = trial(Observer(task), dest, case, ch, weight, seen)
            except BaseException:
                save(dest / "infrastructure.json", dict(case=case, traceback=traceback.format_exc(),
                                                       claims_budget=True, time_ns=time.time_ns()))
                raise
        send(ch)
        match(receive(ch), dict(**peer_id, calls=sum(r["replans"] for r in results.values())))
        save(folder / "complete.json", dict(results=results, episodes=len(results),
                                            plan=checksum(folder / "plan.json")))
        if all((root / k / "controller.json").is_file() for k in CASES):
            save(root / "complete.json", dict(episodes=len(CASES),
                                               results={k: read(root / k / "result.json") for k in CASES}))
        print("COMPLETE", session, len(results), flush=True)
    finally:
        if task is not None:
            task.close()
        app.close()


if __name__ == "__main__":
    main()
