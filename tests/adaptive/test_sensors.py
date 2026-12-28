"""CPU fixtures for the same raw packets consumed online and by all feature banks."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import adaptive_sensors as sensors


def observations(n, dim=9):
    return [(np.full(dim, i, np.float32), np.full((2, 256, 256, 3), i, np.uint8),
             np.full((2, 28, 16), i, np.uint8)) for i in range(n)]


@pytest.mark.parametrize("dim", [8, 9])
def test_online_and_batched_segment_alignment(dim):
    obs = observations(66, dim)
    ticks = np.array([9, 10, 13, 17, 39, 40, 41, 61])
    vi, ti, length = sensors.window_indices(ticks, np.full_like(ticks, 9))
    np.testing.assert_array_equal(vi, np.maximum(ticks[:, None] - [*range(31, 0, -2), 0], 9))
    np.testing.assert_array_equal(ti, np.maximum(ticks[:, None] - np.arange(31, -1, -1), 9))
    assert np.all(vi[1:, :-1] < ticks[1:, None])
    for i, tick in enumerate(ticks):
        packet = sensors.pack_history(obs[max(9, tick - 31):tick+1])
        assert packet["length"] == length[i] == min(tick - 9, 31)
        assert isinstance(packet["length"], np.int64)
        np.testing.assert_array_equal(packet["state"], obs[tick][0])
        np.testing.assert_array_equal(packet["rgb"][:, 0, 0, 0, 0], vi[i])
        np.testing.assert_array_equal(packet["touch"][:, 0, 0, 0], ti[i])


def test_bad_packets_fail():
    with pytest.raises(ValueError):
        sensors.pack_history([])
    with pytest.raises(ValueError):
        sensors.pack_history(observations(1) * 33)
    with pytest.raises(ValueError):
        sensors.pack_history(observations(1, 36))
    with pytest.raises(ValueError):
        sensors.window_indices([0, 1], [0, 2])
    with pytest.raises(ValueError):
        sensors.window_indices([1.5])


class Video:
    def __init__(self):
        self.clips = []

    def encode_pooled(self, x):
        self.clips.append(x[..., 0, 0, 0].clone() * 255)
        b, cams, t = x.shape[:3]
        assert cams == 2 and x.shape[3:] == (3, 256, 256)
        codes = torch.arange(cams * (t // 2) * 16).reshape(1, -1, 1).float()
        return codes.expand(b, -1, 1024)


def test_camera_time_order_no_current_leak_or_empty_history_call():
    vm = Video()
    rgb = torch.arange(34, dtype=torch.uint8)[:, None, None, None, None].expand(-1, 2, 256, 256, 3)
    out = sensors.encode_sequence(vm, None, None, None, rgb, None, [0, 4, 32], mode="V")
    assert set(out) == {"current", "past", "length"}
    assert len(vm.clips) == 2
    torch.testing.assert_close(vm.clips[0], torch.tensor([0., 4., 32.])[:, None, None].expand(-1, 2, 4))
    past = torch.stack([(t - torch.arange(31, 0, -2)).clamp_min(0) for t in (4, 32)])
    torch.testing.assert_close(vm.clips[1], past[:, None, :].expand(-1, 2, 16).float())
    assert out["current"].shape == out["past"].shape == (3, 64, 1024)
    assert out["current"].dtype == out["past"].dtype == torch.float16
    assert out["past"][0].count_nonzero() == 0
    assert out["past"][1, ::16, 0].tolist() == [24, 88, 152, 216]
    assert out["current"][0, ::16, 0].tolist() == [0, 16, 32, 48]
    vm.clips.clear()
    sensors.encode_sequence(vm, None, None, None, rgb, None, [0], mode="V")
    assert len(vm.clips) == 1


def test_nh_never_invokes_history(monkeypatch):
    vm = Video()
    rgb = torch.arange(33, dtype=torch.uint8)[:, None, None, None, None].expand(-1, 2, 256, 256, 3)
    pads = torch.zeros(33, 2, 28, 16, dtype=torch.uint8)
    monkeypatch.setattr(sensors, "tactile_tokens", lambda *a: (None, None))
    out = sensors.encode_sequence(vm, None, torch.tensor(0), None, rgb, pads, [32], mode="NH")
    assert "past" not in out and out["length"].item() == 31
    assert len(vm.clips) == 1 and vm.clips[0].eq(32).all()


@pytest.mark.parametrize("height,width", [(28, 16), (224, 128)])
def test_z_matches_original_ae_instant_from_single_pass(tmp_path, height, width):
    from sim_touch_codes import make_model
    from train_policy import FrozenTactileTokenizer

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        original = make_model("cpu")
        ckpt = {k: v.state_dict() for k, v in original.items()}
        rest = torch.rand(2, 28, 16)
        old = FrozenTactileTokenizer(dict(ckpt, no_vq=True, rest=rest.view(1, 2, 1, 1, 28, 16), scale=.038))
        x = torch.randint(256, (2, 32, 2, height, width), dtype=torch.uint8)
    path = tmp_path / "sensor.pt"
    torch.save(dict(enc=ckpt["enc"], vq=ckpt["vq"], rest=rest, scale=.038), path)
    net, rest, scale = sensors.load_sensor(path, "cpu")
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert not net["vq"].ema_enabled
    spatial, counts = [], []
    old.enc.register_forward_hook(lambda m, a, out: spatial.append(out))
    net["enc"].register_forward_hook(lambda m, a, out: counts.append(out.shape))
    y = x.transpose(1, 2).contiguous()
    if width == 16:
        y = y.repeat_interleave(8, -1).repeat_interleave(8, -2)
    expected = old.encode_tactile(y.float() / 255).half()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z, instant = sensors.tactile_tokens(net, rest, scale, x)
    assert counts == [(4, 32, 64)]
    assert torch.equal(z, expected)
    assert torch.equal(instant, spatial[0][:, -1].reshape(2, 2, 64).half())
    assert z.dtype == instant.dtype == torch.float16
    assert not z.requires_grad and not instant.requires_grad
    with pytest.raises(RuntimeError):
        sensors.load_sensor(dict(enc={}, vq=ckpt["vq"], rest=rest, scale=.038), "cpu")
