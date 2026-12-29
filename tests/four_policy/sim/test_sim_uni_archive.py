"""Synthetic tensor fixtures only. Exercise native snapshot, readback and CPU media in isolation."""
from collections import deque
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from eval_univtac_vt import OFFICIAL_DIGESTS
from four_policy.sim import contract as c, uni
from four_policy.sim.audit import Movie, audit, check_pts
from recog07_freeze_rollout_io import hashes, publish
from tacmind_rollout import checksum, read
from uni_eval_protocol import OFFICIAL, binary
from univtac_data import CAMERAS, TACTILE
from univtac_vt_data import SHAPES, scale
from univtac_vt_protocol import lookup, sha_array


def tensors():
    calls = []
    target = torch.zeros(1, 9)
    fields = SimpleNamespace(joint_pos_target=target, joint_stiffness=target, joint_damping=target, joint_vel=target)
    view = SimpleNamespace(get_dof_position_targets=lambda: target, get_dof_velocity_targets=lambda: target)
    names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
    robot = SimpleNamespace(joint_names=names, data=fields, _joint_pos_target_sim=target, root_physx_view=view)
    manager = SimpleNamespace(robot=robot, _all_ids=torch.arange(9))

    def observation():
        t = len(calls)
        calls.append(t)
        pose = torch.tensor([0., 0., 0., 1., 0., 0., 0.])
        rgb = [torch.full(shape, t*12+j, dtype=torch.uint8) for j, shape in enumerate(SHAPES)]
        return dict(embodiment=dict(joint=torch.full((9,), t*.001), ee=pose),
                    observation={k: dict(rgb=x) for k, x in zip(CAMERAS, rgb[:2])},
                    tactile={k: dict(rgb_marker=x, press_depth=torch.tensor([0.]))
                             for k, x in zip(TACTILE, rgb[2:])},
                    actor=dict(rough_prism=pose, green_pad=pose, orange_pad=pose))

    task = SimpleNamespace(_robot_manager=manager, choice="rough", _get_observations=observation,
                           check_success=lambda: False)
    return uni.Observer(task), calls


def test_u1_snapshot_readback_and_early_stop_archive(tmp_path):
    ep, media = tmp_path / "synthetic", tmp_path / "media"
    (ep / "native/video").mkdir(parents=True)
    (ep / "requests").mkdir()
    ids = dict(c.key(c.UNI, "diffusion", 1, 8800), revision="1"*40, checkpoint_sha256="2"*64,
               job_sha256="3"*64, completed_sha256="4"*64, manifest_sha256="5"*64)
    proof = dict(task=c.UNI, method="diffusion", train_seed=1, weights_sha256=ids["checkpoint_sha256"],
                 passed=True, checks=[dict(episode=83, t=t, rng=c.noise_seed(c.UNI, 83, t),
                                           full=dict(passed=True), prefix=dict(passed=True)) for t in (0, 1, 8)])
    stats = {"observation."+k: dict(mean=0., std=1.) for k in ("state", "images.front", "images.wrist",
                                                              "images.left", "images.right")}
    publish(ep / "worker.json", dict(ids, preflight=proof, stats=stats))
    publish(ep / "claimed.json", dict(ids, upstream=uni.REV, config=uni.CLEAN51, recipe=uni.RECIPE,
                                      simulator=dict(zip(OFFICIAL, OFFICIAL_DIGESTS)), no_retry=True))
    wrapped, calls = tensors()
    history = deque(maxlen=2)
    states, clock, book = [], [], {}
    n = 9
    native = ep / "native/video/8800_failed.mp4"
    with ZipFile(ep / "rgb.zip", "x") as rgb, Movie(native, 10, threads=1) as movie:
        for t in range(n+1):
            wrapped.task._physics_step_count = 40+2*t
            pair, row = uni.snapshot(wrapped, rgb, t)
            states.append(row)
            if t:
                movie.frame(np.full((32, 32, 3), t*12, "u1"))
            else:
                history.append(pair)
            history.append(pair)
            if t not in (0, 8):
                continue
            req = uni.packet(history, "8800_diffusion_tactile", t)
            obs = np.moveaxis(req["images"], -1, 2).astype("f")/255
            rng = c.noise_seed(c.UNI, 8800, t)
            path = ep / "requests" / f"{t:04d}.npz"
            uni.arrays(path, **req, raw_sha=sha_array(req["raw"]), images_sha=sha_array(req["images"]),
                       weight=binary(ids["checkpoint_sha256"]), lut=lookup(req["images"], obs),
                       normalized_sha=sha_array(obs), normalized_state=scale(req["raw"]), rng=rng,
                       normalized_touch=obs[:, 2:], features_var=np.ones((2, 4)), block=np.zeros((16, 8), "f"),
                       compute_ms=1., worker_ms=2.)
            book[path.name] = checksum(path)
            ix = [max(0, t-1), t]
            clock.append(dict(t=t, rng=rng, executed=min(8, n-t), request_sha256=book[path.name],
                              rgb_indices=ix, touch_indices=ix))
    assert calls == list(range(10)) and len(wrapped.rows) == n+1
    publish(ep / "reset.json", dict(states[0], choice="rough"))
    publish(ep / "requests.json", book)
    publish(ep / "request_clock.json", clock)
    terminal = dict(ids, success=False, steps=n, reason="early_stop", official_valid=True)
    publish(ep / "terminal.json", terminal)
    publish(ep / "native/metadata.json", {"8800": dict(result="failed", cost_physics_step=40+2*n)})
    uni.arrays(ep / "trajectory.npz", **{k: np.stack([r[k] for r in states]) for k in states[0]},
               predicted=np.zeros((2, 16, 8), "f"), target=np.zeros((n, 8), "f"), time=np.arange(n+1)/60,
               compute_ms=[1., 1.], worker_ms=[2., 2.])
    files = ("trajectory.npz", "rgb.zip", "requests.json", "request_clock.json",
             "reset.json", "claimed.json", "terminal.json")
    result = dict(terminal, policy="diffusion_tactile", checkpoint=ids["checkpoint_sha256"], prefix_start=1,
                  max_steps=300, replans=2, force=False, clock_hz=60, physical_hz=120, goal="orange",
                  choice="rough", contact_initialization="official pre_move", files={k: checksum(ep/k) for k in files})
    publish(ep / "result.json", result)
    publish(ep / "controller.json", wrapped.seal(ep, result))
    uni.seal(ep, ids, result, choice="rough", goal="orange")
    before = hashes(ep)
    alias = tmp_path / "alias"
    alias.symlink_to(ep, target_is_directory=True)
    for dest in (ep / "media", alias / "media", ep / "sub" / ".." / "media"):
        with pytest.raises(ValueError, match="outside the original"):
            audit(ep, out=dest)
    assert not (ep / "sub").exists()
    summary = audit(ep, out=ep / "unused" / ".." / ".." / media.name)
    assert not (ep / "unused").exists()
    sealed = hashes(media)
    with pytest.raises(ValueError, match="another sealed archive"):
        audit(ep, out=media / "nested")
    with pytest.raises(ValueError, match="new output"):
        audit(ep, out=media)
    assert hashes(media) == sealed
    assert summary == audit(ep, verify_dir=media, weight="2"*64)
    assert summary["native_task"] == c.UNI and summary["noise_seed0"] == 3368463095
    assert summary["video_decodable"] and summary["prefix_length"] == 8 and summary["prefix_start"] == 1
    assert hashes(ep) == before and summary["official_valid"] and not summary["success"]
    assert summary["reason"] == "early_stop" and summary["decoded_frames"] == 10
    assert read(media / "video.json")["native"]["decoded_frames"] == 9
    with pytest.raises(ValueError, match="frame clock"):
        check_pts(native, n+1, 10)
    with pytest.raises(ValueError, match="wrong checkpoint"):
        audit(ep, weight="a"*64)
    (media / "score.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="media seal"):
        audit(ep, verify_dir=media)
    (ep / "terminal.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed or missing"):
        audit(ep)
