"""CPU contracts for the actual LeRobot adapter. Real-model checks are logged per fit."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vt_baselines.common import KEYS, observation, statistics
from vt_baselines.models import ACTBackbones, _tag_cameras, block, from_noise


@pytest.mark.parametrize("history", [(), (2,)])
def test_channel_identity_and_uint8_sensor_range(history):
    shape = (1, *history)
    state = torch.ones(*shape, 8)
    pixels = torch.arange(4*3, dtype=torch.uint8).view(4, 1, 1, 3).expand(*shape, 4, 256, 256, 3)
    a = observation(state, pixels)
    b = observation(state, pixels.unbind(-4))
    assert tuple(a) == ("observation.state", *KEYS)
    for index, key in enumerate(KEYS):
        assert a[key].shape == (*shape, 3, 256, 256)
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        torch.testing.assert_close(a[key].reshape(-1, 3, 256, 256)[0, :, 0, 0],
                                   torch.arange(index*3, index*3+3).float()/255)
    with pytest.raises(ValueError):
        observation(state, pixels.unbind(-4)[:3])
    with pytest.raises(ValueError):
        observation(state, pixels.float())


def test_stats_concatenation_and_fixed_image_normalization():
    x = np.arange(48, dtype="f").reshape(-1, 8)
    y = np.ones((2, 8), "f")
    moments = statistics([x[:1], x[1:]], [y])
    np.testing.assert_array_equal(moments["observation.state"]["mean"], x.mean(0))
    np.testing.assert_array_equal(moments["action"]["std"], np.full(8, 1e-6, "f"))
    for key in KEYS:
        np.testing.assert_array_equal(moments[key]["mean"].ravel(), np.array([.485, .456, .406], "f"))
    with pytest.raises(ValueError):
        statistics(x[:, :7], y)


def test_act_camera_route_and_zero_latent_contract():
    trunk = ACTBackbones(torch.nn.Linear(2, 1, bias=False))
    values = [torch.tensor([[float(i+1), 1.]]) for i in range(4)]
    wrapped, = _tag_cameras(None, ({"observation.images": values},))
    images = wrapped["observation.images"]
    assert [v.index for v in images] == list(range(4))
    assert images[0].shape == (1, 2)
    assert len({p.data_ptr() for p in trunk.parameters()}) == 3
    sum(trunk(x).sum() for x in images).backward()
    assert [p.grad.tolist() for p in trunk.parameters()] == [[[3., 2.]], [[3., 1.]], [[4., 1.]]]

    def predict(data):
        assert "action" not in data and "action_is_pad" not in data
        assert len(data["observation.images"]) == 4
        return torch.arange(128).reshape(1, 16, 8).float(), (None, None)

    net = SimpleNamespace(eval=lambda: None, normalize_inputs=lambda b: b, model=predict,
                          unnormalize_outputs=lambda b: {"action": b["action"] + 10})
    data = {k: v[:, :, None, None] for k, v in zip(KEYS, values)}
    data.update({"observation.state": torch.ones(1, 8), "action": torch.ones(1, 16, 8)})
    output = block(net, "act", data)
    assert output.shape == (1, 16, 8)
    assert output[0, -1, -1] == 137


def test_explicit_draw_preserves_all_slots_and_twenty_steps():
    class Scheduler:
        def set_timesteps(self, n):
            self.timesteps = list(range(n))[::-1]

        def step(self, pred, t, x):
            return SimpleNamespace(prev_sample=x + pred)

    calls = []
    cond = torch.ones(2, 3)

    def unet(x, steps, global_cond):
        calls.append(int(steps[0]))
        assert global_cond is cond
        return torch.ones_like(x)

    net = SimpleNamespace(noise_scheduler=Scheduler(), num_inference_steps=20, unet=unet)
    x = torch.arange(256).float().reshape(2, 16, 8)
    torch.testing.assert_close(from_noise(net, cond, x), x+20)
    assert calls == list(range(19, -1, -1))
    with pytest.raises(ValueError):
        from_noise(net, cond, x[:, 1:])
