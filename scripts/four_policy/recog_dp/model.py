"""Stock LeRobot DiffusionPolicy, native Recog state and four ordered VT slots."""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import torch

from vt_baselines.common import KEYS, digest, sha
from vt_baselines.models import IMPLEMENTATION

from .protocol import (BATCH, EDGE, H, METHOD, NATIVE_TASK, PREFIX, SENSORS, STEPS,
                       TASK, check)

STATE = "observation.state"
INPUTS = (STATE, *KEYS)
CONFIG_SHA = "3de30b72c0539269a854518b780101908675e370f12f20fefe80e0fb021221da"
NORMALIZE_SHA = "b266de275633ae8b636b59cb563b55b36a50d48ad8637e686a82fed72cffed56"
CONFIG = dict(task=TASK, native_task=NATIVE_TASK, arm=METHOD, seed_rule="1000+seed",
              keys=list(KEYS), sensors=list(SENSORS), state_dim=9, action_dim=8,
              image_shape=[3, EDGE, EDGE], image_preprocessing="RGB24 INTER_AREA /255 ImageNet",
              batch=BATCH, steps=STEPS, horizon=H, n_obs_steps=2, prefix=PREFIX, prefix_start=1,
              label_offsets=list(range(-1, H-1)), action_offset=0, pad_first=True,
              units="7 absolute rad, continuous gripper [-1,1]", proprio="joint_pos[9]",
              optimizer="AdamW fused", lr=1e-4, betas=[.95, .999], weight_decay=1e-6, grad_clip=10,
              precision="bf16 autocast, high matmul", schedule="500 warmup, cosine",
              train_sampler="torch.randint CUDA with replacement, independent 1000+seed",
              criterion="epsilon MSE, padded slot masked before mean",
              vision="shared ResNet18, ordered per-camera features", initialization="random",
              ema="min(.9999,1-step**(-.75))", sampling="DDIM 20, train T=100, clip_sample=False",
              draw_count=1, noise_key="0/recog/07/{scene}/{t}/rgb_dev")


def runtime_sources():
    here = Path(__file__).resolve().parent
    return {name: sha(here / name) for name in ("model.py", "protocol.py", "worker.py")}


def image_stats(moments):
    result = {key: {op: np.asarray(value, np.float32) for op, value in pair.items()}
              for key, pair in moments.items()}
    check(set(result) == {STATE, "action"}, "statistics fields")
    for key, width in ((STATE, 9), ("action", 8)):
        pair = result[key]
        check(set(pair) == {"mean", "std"} and all(x.shape == (width,) and np.isfinite(x).all()
              for x in pair.values()) and (pair["std"] >= 1e-6).all(), "invalid training moments")
    for key in KEYS:
        result[key] = dict(mean=np.array([.485, .456, .406], "f")[:, None, None],
                           std=np.array([.229, .224, .225], "f")[:, None, None])
    return result


def check_stats(net, moments):
    for key, pair in image_stats(moments).items():
        layers = (net.normalize_targets, net.unnormalize_outputs) if key == "action" else (net.normalize_inputs,)
        for layer in layers:
            buffer = getattr(layer, "buffer_" + key.replace(".", "_"))
            for op, value in pair.items():
                np.testing.assert_array_equal(buffer[op].detach().cpu().numpy(), value)


def build(moments, device):
    from lerobot.configs.types import FeatureType as F, NormalizationMode, PolicyFeature
    from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.common.policies.normalize import Normalize
    import diffusers
    check(sha(inspect.getfile(DiffusionPolicy)) == IMPLEMENTATION[METHOD]
          and sha(inspect.getfile(DiffusionConfig)) == CONFIG_SHA
          and sha(inspect.getfile(Normalize)) == NORMALIZE_SHA
          and diffusers.__version__ == "0.33.1", "unexpected LeRobot or diffusers version")
    features = {STATE: PolicyFeature(F.STATE, (9,))}
    features.update({key: PolicyFeature(F.VISUAL, (3, EDGE, EDGE)) for key in KEYS})
    cfg = DiffusionConfig(
        device=torch.device(device).type, input_features=features,
        output_features={"action": PolicyFeature(F.ACTION, (8,))},
        normalization_mapping={k: NormalizationMode.MEAN_STD for k in ("STATE", "VISUAL", "ACTION")},
        n_action_steps=PREFIX, n_obs_steps=2, horizon=H, crop_shape=None, crop_is_random=False,
        noise_scheduler_type="DDIM", num_train_timesteps=100, num_inference_steps=20,
        do_mask_loss_for_padding=True, clip_sample=False, drop_n_last_frames=0)
    check(tuple(cfg.image_features) == KEYS and cfg.prediction_type == "epsilon"
          and not cfg.use_separate_rgb_encoder_per_camera and cfg.pretrained_backbone_weights is None
          and cfg.use_group_norm and cfg.optimizer_lr == CONFIG["lr"]
          and list(cfg.optimizer_betas) == CONFIG["betas"]
          and cfg.optimizer_weight_decay == CONFIG["weight_decay"], "DP configuration drift")
    return DiffusionPolicy(cfg, dataset_stats=image_stats(moments)).to(device)


def observation(state, images):
    check(state.ndim == 3 and state.shape[1:] == (2, 9) and state.dtype == torch.float32
          and images.shape == (len(state), 2, 4, EDGE, EDGE, 3) and images.dtype == torch.uint8
          and state.device == images.device, "invalid two-frame VT observation")
    return {STATE: state, **{key: view.movedim(-1, -3).float().div_(255)
                             for key, view in zip(KEYS, images.unbind(2), strict=True)}}


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


@torch.inference_mode()
def sample(model, data, noise_seed, evidence=None):
    """Return all 16 raw slots. The control bridge alone selects [1,5)."""
    check(not model.training and 0 <= noise_seed < 2**32, "invalid inference mode or noise")
    values = model.normalize_inputs({k: data[k] for k in INPUTS})
    values["observation.images"] = torch.stack([values[k] for k in KEYS], dim=-4)
    dp = model.diffusion
    captured = []
    if evidence is not None:
        hook = dp.rgb_encoder.register_forward_hook(lambda _, x, y: captured.append((x[0], y)))
    try:
        cond = dp._prepare_global_conditioning(values)
    finally:
        if evidence is not None:
            hook.remove()
    generator = torch.Generator(device=cond.device).manual_seed(int(noise_seed))
    u = dp.conditional_sample(len(cond), global_cond=cond, generator=generator)
    raw = model.unnormalize_outputs({"action": u})["action"]
    check(raw.shape == (len(cond), H, 8) and torch.isfinite(raw).all(), "bad DDIM output")
    if evidence is not None:
        check(len(captured) == len(cond) == 1, "expected one worker request")
        encoded, feature = captured[0]
        check(torch.equal(encoded, values["observation.images"].flatten(0, 2)), "encoder input order")
        feature = feature.reshape(2, 4, -1).float().var(-1).cpu().numpy()
        check(np.isfinite(feature).all(), "nonfinite encoder output")
        evidence.update(noise_seed=int(noise_seed), input_sha256={
            key: array_sha(values[key][0].cpu().numpy()) for key in INPUTS},
            feature_var={k: feature[:, i].tolist() for i, k in enumerate(KEYS)})
    return raw
