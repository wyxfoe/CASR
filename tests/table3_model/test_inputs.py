"""In-memory training cache, packet transport and deployment replay on CPU."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .reference import CURRENT, PARENTS, ROWS, VISION, channels


TICKS = (0, 4, 52)


class TracedVideo:
    """Record actual encoder inputs and return distinguishable synthetic JEPA slots."""
    def __init__(self):
        self.clips = []

    def encode_pooled(self, x):
        batch, cameras, frames = x.shape[:3]
        pixels = x[:, :, :, 0, 0, 0]
        self.clips.append((pixels * 255).round().int())
        pair = pixels.reshape(batch, cameras, frames // 2, 2).mean(-1)
        index = torch.arange(cameras * (frames // 2) * 16).reshape(1, cameras, -1, 16)
        phase = pair[..., None] + index * .01
        return (phase.flatten(1)[..., None] * torch.arange(1, 1025) * .01).sin()


@pytest.fixture
def packets():
    from adaptive_sensors import pack_history

    rows = torch.arange(53, dtype=torch.uint8)[:, None] + torch.tensor([0, 100], dtype=torch.uint8)
    rgb = rows[:, :, None, None, None].expand(-1, -1, 256, 256, 3)
    pads = rows[:, :, None, None].expand(-1, -1, 28, 16)
    states = torch.randn(53, 9)
    observations = list(zip(states.numpy(), rgb.numpy(), pads.numpy()))
    raw = [pack_history(observations[max(t - 31, 0):t + 1]) for t in TICKS]
    return rgb, pads, raw


@pytest.mark.parametrize("row", ROWS)
def test_mode_specific_encoding_and_wire(row, packets, monkeypatch):
    import adaptive_client as wire
    import adaptive_sensors as sensors

    rgb, pads, raw = packets
    vm, touches = TracedVideo(), []

    def tactile(net, rest, scale, touch):
        touches.append(touch[..., 0, 0])
        return torch.zeros(len(touch), 16, 512), torch.zeros(len(touch), 2, 64)

    monkeypatch.setattr(sensors, "tactile_tokens", tactile)
    data = sensors.encode_sequence(vm, None, torch.tensor(0), None, rgb,
                                   None if row in VISION else pads, TICKS, mode=row)
    # The legacy NF encoder returns an unused instant feature. Its policy drops it.
    assert set(data) == channels(row) | ({"instant"} if row == "NF" else set())
    assert data["length"].tolist() == [0, 4, 31]
    assert len(vm.clips) == (1 if row in CURRENT else 2)
    ticks = torch.tensor(TICKS)[:, None]
    cameras = torch.tensor([0, 100])[None, :, None]
    assert torch.equal(vm.clips[0], (ticks[:, :, None] + cameras).expand(-1, -1, 4))
    if row not in CURRENT:
        past = (ticks[1:] - torch.arange(31, 0, -2)).clamp_min(0)
        assert torch.equal(vm.clips[1], past[:, None, :] + cameras)
        assert data["past"][0].count_nonzero() == 0
    assert len(touches) == int(row not in VISION)
    if touches:
        expected = (ticks - torch.arange(31, -1, -1)).clamp_min(0)
        assert torch.equal(touches[0].transpose(1, 2), expected[:, None, :] + cameras)

    sent, received = set(), {}
    for packet in raw:
        meta, arrays, sent = wire.encode_packet(packet, row, sent)
        assert ("touch" in arrays) == (row not in VISION)
        assert len(meta["frames"]) == (1 if row in CURRENT else 17)
        if row in CURRENT:
            np.testing.assert_array_equal(arrays["rgb"], packet["rgb"][-1:])
        decoded, received = wire.decode_packet(meta, arrays, row, received)
        assert decoded["length"] == packet["length"]
        np.testing.assert_array_equal(decoded["state"], packet["state"])
        expected = np.repeat(packet["rgb"][-1:], 17, axis=0) if row in CURRENT else packet["rgb"]
        np.testing.assert_array_equal(decoded["rgb"], expected)
        if row not in VISION:
            np.testing.assert_array_equal(decoded["touch"], packet["touch"])


@pytest.mark.parametrize("row", PARENTS)
def test_cached_and_worker_replay_same_noise_and_midpoints(row, packets, activate):
    from adaptive_bank import Bank
    from adaptive_client import decode_packet, encode_packet
    from adaptive_infer import Worker
    from adaptive_policy import make_policy, physical
    from adaptive_sensors import encode_sequence
    from sim_touch_codes import make_model
    from train_tacmind import noise

    rgb, pads, raw = packets
    model = make_policy(row, "recog07", 0, "cpu").eval()
    activate(model["casr"])
    vm = TracedVideo()
    sensor = make_model("cpu").eval().requires_grad_(False)
    rest, scale = torch.rand(2, 28, 16), .7
    norm = dict(cm=torch.randn(9), cs=torch.rand(9) + .7, ym=torch.randn(8), ys=torch.rand(8) + .3)
    bank = Bank.__new__(Bank)
    bank.features = encode_sequence(vm, sensor, rest, scale, rgb, pads, TICKS)
    cached = bank.batch(row, torch.arange(len(TICKS)))
    worker = SimpleNamespace(mode=row, task="recog07", model=model, norm=norm, device=torch.device("cpu"),
                             vm=vm, net=sensor, rest=rest, scale=scale)
    scene = 9000
    state = torch.from_numpy(np.stack([p["state"] for p in raw]))
    eps = torch.stack([noise(0, "recog/07", scene, t) for t in TICKS])
    # The receipt checker compares a batch of cached predictions with singletons.
    with torch.inference_mode():
        batched = physical(model, norm, cached, state, eps)
    for i, (tick, packet) in enumerate(zip(TICKS, raw)):
        meta, arrays, _ = encode_packet(packet, row, set())
        decoded, _ = decode_packet(meta, arrays, row, {})
        vm.clips.clear()
        projections, steps, selectors = [], [], []

        def record_step(_, args, kwargs, out):
            steps.append((args[0], args[1], kwargs["global_cond"], out))

        with ExitStack() as hooks:
            hooks.enter_context(model["memory"].register_forward_hook(
                lambda _, args, out: projections.append(args)))
            hooks.enter_context(model["net"].register_forward_hook(record_step, with_kwargs=True))
            if row not in VISION:
                hooks.enter_context(model["casr"].attn_q.register_forward_hook(
                    lambda _, args, out: selectors.append(args[0])))
            # Only the in-process numerical method. No worker startup or sockets.
            reply = Worker.plan(worker, scene, tick, decoded)
        assert len(vm.clips) == (1 if row in CURRENT or tick == 0 else 2)
        assert len(projections) == 1 and len(steps) == 20
        assert len(selectors) == (0 if row in VISION else 20)
        if selectors:
            assert all(x.shape == (1, 1 if row == "NF_SHARED" else 16, 512) for x in selectors)
            assert all(not torch.equal(a, b) for a, b in zip(selectors, selectors[1:]))
        np.testing.assert_array_equal(reply["noise"], eps[i].numpy())
        assert np.all(reply["gates"][:, :, 0] == -1)
        assert np.all(reply["gates"][:, :, 1] == -1) == (row in VISION)
        with torch.inference_mode():
            x = eps[i:i + 1]
            for j in range(10):
                (x0, t0, c0, v0), (half, t1, c1, v1) = steps[2*j:2*j + 2]
                torch.testing.assert_close(c0, (state[i:i + 1] - norm["cm"]) / norm["cs"])
                assert torch.equal(c0, c1)
                torch.testing.assert_close(t0, torch.tensor([j / 10]))
                torch.testing.assert_close(t1, torch.tensor([(j + .5) / 10]))
                torch.testing.assert_close(x0, x)
                torch.testing.assert_close(half, x0 + .05 * v0)
                x = x0 + .1 * v1
            torch.testing.assert_close(torch.from_numpy(reply["target"]), (x * norm["ys"] + norm["ym"])[0])
            feature = {k: v[i:i + 1] for k, v in cached.items()}
            singleton = physical(model, norm, feature, state[i:i + 1], eps[i:i + 1])
        np.testing.assert_array_equal(reply["target"], singleton[0].numpy())
        error = np.abs(reply["target"] - batched[i].numpy())
        assert error[:, :7].max() <= .005 and error[:, 7].max() <= .05
