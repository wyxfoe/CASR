"""Synthetic CPU tests of the Recog 07 VT adapter and transfer gate."""
from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from four_policy.recog_dp import bank, deploy_check, model, prepare, protocol, train, worker
from train_rgb_baseline import batch as native_batch
from train_rgb_baseline import offsets, sample_seed as native_seed, statistics
from vt_baselines.common import KEYS, digest
from vt_baselines.models import IMPLEMENTATION


def recording():
    state = np.arange(45, dtype="f").reshape(5, 9)
    streams = {"state": state}
    for i, (name, shape) in enumerate(zip(protocol.SENSORS, protocol.RAW)):
        colors = np.array([[i*30+t, 121+t, 250-i] for t in range(5)], dtype="u1")
        streams[name] = np.broadcast_to(colors[:, None, None, :], (5, *shape))
    return streams


def test_frames_actions_and_mask_match_native():
    images = torch.arange(6, dtype=torch.uint8)[:, None, None, None, None].expand(6, 4, 256, 256, 3)
    state = torch.arange(54, dtype=torch.float32).view(6, 9)
    y = torch.arange(18*8, dtype=torch.float32).view(18, 8)
    t, previous, future = protocol.indices(len(y))
    for ref, val in zip(offsets(len(y)), (t, previous, future)):
        np.testing.assert_array_equal(ref, val)
    target = torch.cat((y[future], y[future]+1000))
    data = dict(images=images, state=state, target=target, prev=torch.from_numpy(np.r_[previous, previous+3]))
    idx = torch.arange(6)
    actual = bank.batch(data, idx)
    ref = native_batch({**data, "images": images[:, :2]}, "diffusion", idx)
    for key in ("action", "action_is_pad", model.STATE):
        torch.testing.assert_close(actual[key], ref[key], rtol=0, atol=0)
    assert actual["action_is_pad"].nonzero().tolist() == [[0, 0], [3, 0]]
    assert torch.equal(actual["action"][:, 1:5], target[:, :4])
    assert torch.equal(actual["action"][:, 0], target[data["prev"], 0])
    for key in KEYS:
        assert torch.equal(actual[key][:, 0, 0, 0, 0], data["prev"].float()/255)
    with pytest.raises(ValueError):
        protocol.indices(15)


def test_statistics_native_training_support_and_fixed_channels():
    rng = np.random.default_rng(11)
    x, y = [rng.random((22133, n), dtype=np.float32) for n in (9, 8)]
    x[:, 8] = 0
    moments = prepare.stats(x, y)
    values = model.image_stats(moments)
    ref = statistics([x], [y])
    for key in ("observation.state", "action"):
        for op in ("mean", "std"):
            np.testing.assert_array_equal(values[key][op], ref[key][op])
    for key in KEYS:
        for op in ("mean", "std"):
            np.testing.assert_array_equal(values[key][op], ref["observation.images.agentview"][op])
    assert values[model.STATE]["std"][8] == np.float32(1e-6)
    with pytest.raises(ValueError, match="support"):
        prepare.stats(x[:-1], y[:-1])


def test_raw_rgb_slot_order_and_timing():
    probe = recording()
    for t, ticks in ((0, [0, 0]), (4, [3, 4])):
        state, views = bank.packet(probe, t)
        observed = worker.online(state, dict(reversed(list(views.items()))), "cpu")
        assert tuple(observed) == model.INPUTS
        np.testing.assert_array_equal(observed[model.STATE][0], probe["state"][ticks])
        for slot, sensor in zip(KEYS, protocol.SENSORS):
            for pos, tick in enumerate(ticks):
                rgb = probe[sensor][tick, 0, 0].astype("f")/255
                np.testing.assert_array_equal(observed[slot][0, pos, :, 0, 0], rgb)
    with pytest.raises(ValueError, match="registered"):
        bank.packet(probe, 1)
    with pytest.raises(ValueError, match="joint_pos"):
        worker.online(state[:, :8], views, "cpu")
    with pytest.raises(ValueError, match="both"):
        worker.online(state, dict(views, goal=0), "cpu")
    with pytest.raises(ValueError, match="both"):
        worker.online(state, {k: v for k, v in views.items() if k != "gsmini_right"}, "cpu")
    with pytest.raises(ValueError, match="uint8"):
        worker.online(state, dict(views, gsmini_left=views["wristview"]), "cpu")


def test_s0_noise_key_and_task_identity():
    assert [worker.sample_seed(9000, t) for t in (0, 4)] == [3461913916, 2194370095]
    for scene in (*range(9000, 9005), *range(9100, 9115), protocol.PROBE):
        for t in protocol.TICKS:
            assert worker.sample_seed(scene, t) == native_seed("recog/07", scene, t)
            assert worker.sample_seed(scene, t) != native_seed("recog07", scene, t)
    assert len(set(protocol.ORDERS)) == 3


def metadata(seed):
    return dict(task="recog07", policy="diffusion", seed=seed, train=20933, val=2318, weights="final_ema",
                config=deepcopy(model.CONFIG), config_sha256=digest(model.CONFIG),
                lerobot=IMPLEMENTATION["diffusion"], runtime_sources=model.runtime_sources(),
                order_sha256=protocol.ORDERS[seed], stats={}, stats_sha256=digest({}))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_checkpoint_identity_and_whitelist(seed, tmp_path):
    meta = metadata(seed)
    worker.check_manifest(meta, seed)
    for edit in (dict(task="grasp_classify"), dict(policy="act"), dict(weights="raw"),
                 dict(seed=(seed+1) % 3), dict(order_sha256=protocol.ORDERS[(seed+1) % 3])):
        with pytest.raises(ValueError):
            worker.check_manifest(dict(meta, **edit), seed)
    for field, bad in (("state_dim", 8), ("prefix_start", 0), ("keys", list(KEYS[:2])), ("steps", 1)):
        cfg = dict(meta["config"], **{field: bad})
        with pytest.raises(ValueError):
            worker.check_manifest(dict(meta, config=cfg, config_sha256=digest(cfg)), seed)
    folder = tmp_path / "recog07" / f"diffusion_s{seed}"
    folder.mkdir(parents=True)
    (folder / "completed.json").write_text("{}")
    for resume in (True, False):
        with pytest.raises(ValueError, match="refuse completed"):
            train.run(tmp_path, tmp_path, seed, "f"*40, resume)
    for foreign in (-1, 3, True):
        with pytest.raises(ValueError, match="authorized"):
            train.run(tmp_path, tmp_path, foreign, "f"*40, False)


class DummyDiffusion(torch.nn.Module):
    """Exercise tensor order and hooks without loading a policy or running a sampler."""
    def __init__(self):
        super().__init__()
        self.rgb_encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        self.unet = torch.nn.Identity()
        self.draws = 0

    def _prepare_global_conditioning(self, data):
        encoded = self.rgb_encoder(data["observation.images"].flatten(0, 2))
        return encoded.reshape(len(data[model.STATE]), -1)

    def conditional_sample(self, n, global_cond, generator):
        self.draws += 1
        noise = torch.randn((n, 16, 8), generator=generator)
        for _ in range(20):
            noise = self.unet(noise)
        return noise


class DummyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.diffusion = DummyDiffusion()
        self.normalize_inputs = self.unnormalize_outputs = torch.nn.Identity()


def transfer_fixture():
    net = DummyPolicy().eval()
    probe = recording()
    outputs, requests = [], []
    state = torch.get_rng_state()
    for t in protocol.TICKS:
        evidence = {}
        rng = worker.sample_seed(protocol.PROBE, t)
        out = worker.predict(net, *bank.packet(probe, t), rng, evidence=evidence)
        assert out.shape == (16, 8) and out.dtype == np.float32
        assert set(evidence["input_sha256"]) == set(model.INPUTS)
        assert len(set(evidence["input_sha256"].values())) == 5
        assert set(evidence["feature_var"]) == set(KEYS)
        assert all(len(values) == 2 and min(values) > 0 for values in evidence["feature_var"].values())
        requests.append(dict(t=t, noise_seed=rng, max_abs=0., worker=evidence))
        outputs.append(out)
    assert torch.equal(state, torch.get_rng_state()) and net.diffusion.draws == 2
    probe.update(episode=np.array(protocol.PROBE), t=np.array(protocol.TICKS),
                 expected=np.stack(outputs), noise=np.stack(outputs))
    return net, probe, dict(requests=requests, episode=protocol.PROBE)


def test_single_draw_and_deployment_errors():
    net, probe, reference = transfer_fixture()
    record = dict(requests=[])
    assert deploy_check.replay(net, probe, reference, record)
    assert net.diffusion.draws == 4
    assert [r["indices"] for r in record["requests"]] == [[0, 0], [3, 4]]
    assert all(r["exact"] and r["noise_equal"] and r["inputs_equal"] for r in record["requests"])
    probe["expected"][0, 0, 0] += 1.
    probe["noise"][1, 0, 0] += 1.
    record = dict(requests=[])
    assert not deploy_check.replay(net, probe, reference, record)
    first, second = record["requests"]
    assert first["prefix"]["max_abs"] == 0 and first["full"]["joint_max_mrad"] > 990.
    assert not first["native_close"] and not second["noise_equal"]
    assert not net.diffusion.unet._forward_pre_hooks and not net.diffusion.rgb_encoder._forward_hooks


def test_deploy_retains_failed_attempt(tmp_path, monkeypatch):
    net, probe, reference = transfer_fixture()
    probe["expected"][1, 1, 7] += .1
    np.savez(tmp_path / "probe.npz", **probe)
    (tmp_path / "worker_check.json").write_text(json.dumps(reference))
    (tmp_path / "completed.json").write_text("{}")
    monkeypatch.setattr(deploy_check, "verify_files", lambda *args: dict(device="test", git="0"*40))
    monkeypatch.setattr(deploy_check, "restore", lambda *args: net)
    receipt = tmp_path / "result.json"
    with pytest.raises(ValueError, match="deployment mismatch"):
        deploy_check.run(tmp_path, 0, "a"*64, receipt, torch.device("cpu"))
    report = json.loads(receipt.read_text())
    assert not report["passed"] and len(report["requests"]) == 2
    assert report["requests"][1]["prefix"]["gripper_max_abs"] == pytest.approx(.1)
    with pytest.raises(ValueError, match="refusing"):
        deploy_check.run(tmp_path, 0, "a"*64, receipt, torch.device("cpu"))
