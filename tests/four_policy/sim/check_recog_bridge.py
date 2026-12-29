"""Optional CPU integration check with native TacMind Python helpers and the deployed A adapter.

Supply the project root containing TacMind. All observations and replies are synthetic.
No environment, checkpoint, policy forward, simulator or controller lease is used.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from four_policy.sim import contract, peer, recog_io as wire
from four_policy.sim.recog import aligned
from recog07_freeze_rollout_archive import check_commands
from recog07_freeze_rollout_io import SHAPES, observation
from recog07_freeze_rollout_static import official_source
from tacmind_observer import images


def check(root):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    source = official_source(root)
    sys.path.insert(0, str(root / "TacMind"))
    from benchmark.learning.evaluation_env import policy_goal_after_step, set_policy_action
    from benchmark.learning.evaluation_policy import read_policy_observation
    from benchmark.learning.reporting import action_clipping_report
    from four_policy.recog_dp.worker import online, sample_seed

    ids = dict(contract.key(contract.RECOG, "diffusion", 1, 9100), checkpoint_sha256="b"*64)
    blocks = np.arange(2*16*8, dtype="f").reshape(2, 16, 8)/100-1.25
    calls = []

    def reply(_, state, pixels, rng, *, evidence):
        i = len(calls)
        t = i*4
        ix = [max(0, t-1), t]
        calls.append(t)
        assert rng == sample_seed(ids["scene"], t)
        data = online(state, pixels, torch.device("cpu"))
        np.testing.assert_array_equal(data["observation.state"][0, :, 0], ix)
        for j, key in enumerate(wire.IMAGE_KEYS):
            assert data[key].shape == (1, 2, 3, 256, 256)
            np.testing.assert_allclose(data[key][0, :, :, 0, 0], (10*np.array(ix)[:, None]+j+np.arange(3))/255)
        evidence.update(input_sha256={k: wire.sha_array(v[0].numpy()) for k, v in data.items()},
                        feature_var={k: [1., 1.] for k in wire.IMAGE_KEYS}, noise_seed=rng)
        return blocks[i]

    limits = torch.tensor([[[-.75, .75]]*7])
    arm = SimpleNamespace(position_limits=limits, position_actions=lambda x: (x-.1)/.5)
    targets, commands = [], []
    client, worker = socket.socketpair()
    client.settimeout(10)
    worker.settimeout(10)
    with client, worker, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(peer.episode, worker, ids, None, reply)
        runner = wire.Runner(client, ids)
        runner.consumed = True
        runner.reset()
        for t in range(7):
            frames = {key: (torch.zeros((1, *shape), dtype=torch.uint8)+10*t+j+torch.arange(3, dtype=torch.uint8))
                      for j, (key, shape) in enumerate(SHAPES.items())}
            q = torch.arange(9, dtype=torch.float32)[None]+t
            robot = SimpleNamespace(data=SimpleNamespace(joint_pos=q))
            buf = dict(vision={k: frames[k] for k in wire.SENSORS[:2]},
                       tactile=dict(left=frames["gsmini_left"], right=frames["gsmini_right"]))
            env = SimpleNamespace(scene={"robot": robot}, obs_buf=buf)
            packet = read_policy_observation(env, None, "casr", {}, policy_views=runner.views,
                                             tactile_views=runner.tactile_views, observe=runner.needs_observation)
            expected = observation(q[0].numpy(), dict(images(env)))
            assert packet.keys() == expected.keys() and all(torch.equal(packet[k], v) for k, v in expected.items())
            raw = runner.select_action(packet)
            np.testing.assert_array_equal(raw[0], blocks[t//4, 1+t%4])
            command = torch.empty_like(raw)
            applied = set_policy_action(raw, command, arm)
            targets.append(torch.stack((raw[0], applied[0])))
            commands.append(command[0].numpy())
        peer.finish(client, ids, len(calls))
        future.result(timeout=10)
    assert calls == [0, 4] and [x["rgb_indices"] for x in runner.requests] == [[0, 0], [3, 4]]
    raw, applied = torch.stack(targets).numpy().transpose(1, 0, 2)
    z = dict(raw_targets=raw, applied_targets=applied, controller_command=np.stack(commands),
             arm_processed=applied[:, :7], finger_processed=np.repeat((applied[:, 7:]+1)*.02, 2, axis=1),
             predicted_chunks=np.stack(runner.chunks))
    joint = dict(arm_position_limits=limits[0].tolist(), arm_scale=[.5]*7, arm_offset=[.1]*7)
    tr = dict(arm_limits=joint["arm_position_limits"],
              contract=dict(joint_action=joint, gripper_action=dict(open=[.04]*2, closed=[0.]*2)))
    with TemporaryDirectory() as temp:
        path = Path(temp)
        clips = action_clipping_report(path, ids["scene"], targets)
        assert clips["arm_steps"] and clips["gripper_steps"]
        check_commands(path, aligned(z), tr, dict(action_clipping=clips, seed=ids["scene"], steps=len(targets)))
    env.policy_terminal_goal_status = dict(success=False)
    assert policy_goal_after_step(env, None, extra_environment=False) is env.policy_terminal_goal_status
    assert not {k.split(".")[0] for k in sys.modules}.intersection({"isaaclab", "isaacsim", "omni"})
    print("RECOG_CPU_BRIDGE_OK", source["benchmark_sha256"], calls, len(targets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    check(parser.parse_args().root.resolve(strict=True))
