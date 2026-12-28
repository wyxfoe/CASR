"""Minimal four-camera bindings to the archived LeRobot ACT and Diffusion policies.

ACT computes the same 2-D positions for each camera, so two concatenated maps
from a single backbone would not encode which finger produced which map.
Keep the existing shared RGB trunk and give each finger its own stock ResNet
copy. DP already concatenates per-camera features in ordered FiLM slots.
"""
from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .common import ARMS, BATCH, H, KEYS, STEPS, check, digest, read, sha

RESNET = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
IMPLEMENTATION = {
    "act": "b0464e05914c3fc4cff8ac89d4ae1d5e84c8355c968bf63062d1fc42f1320241",
    "diffusion": "badee75c1a1597e5664756c1e9dbbfe7b5599ac98b656a2fd14b42a36178f87a",
}


class _View(NamedTuple):
    index: int
    pixels: torch.Tensor

    @property
    def shape(self):
        return self.pixels.shape


def _tag_cameras(_module, inputs):
    """Attach a slot index to each already-normalized image, without a global counter."""
    (batch,) = inputs
    views = batch["observation.images"]
    check(len(views) == 4, "all four image streams required")
    return ({**batch, "observation.images": [_View(i, img) for i, img in enumerate(views)]},)


class ACTBackbones(nn.Module):
    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb
        self.left = copy.deepcopy(rgb)
        self.right = copy.deepcopy(rgb)

    def forward(self, view):
        index, image = view
        return (self.rgb, self.rgb, self.left, self.right)[index](image)


def source_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in ("models.py", "common.py", "training.py")}


def build(arm, stats=None, training=False, device="cuda"):
    from lerobot.configs.types import FeatureType as F, NormalizationMode, PolicyFeature
    check(arm in ARMS, "unknown policy")
    features = {"observation.state": PolicyFeature(F.STATE, (8,))}
    features.update({k: PolicyFeature(F.VISUAL, (3, 256, 256)) for k in KEYS})
    options = dict(device=torch.device(device).type, input_features=features, n_action_steps=8,
                   output_features={"action": PolicyFeature(F.ACTION, (8,))},
                   normalization_mapping={k: NormalizationMode.MEAN_STD for k in ("STATE", "VISUAL", "ACTION")})
    if arm == "act":
        from lerobot.common.policies.act.configuration_act import ACTConfig
        from lerobot.common.policies.act.modeling_act import ACTPolicy
        if training:
            path = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
            check(sha(path) == RESNET, "ResNet-18 initialization mismatch")
        cfg = ACTConfig(**options, chunk_size=H, temporal_ensemble_coeff=None,
                        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if training else None)
        net = ACTPolicy(cfg, dataset_stats=stats)
        check(cfg.use_vae and cfg.n_obs_steps == 1, "native ACT CVAE required")
        net.model.backbone = ACTBackbones(net.model.backbone)
        net.model.register_forward_pre_hook(_tag_cameras)
    else:
        from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
        cfg = DiffusionConfig(**options, n_obs_steps=2, horizon=H, crop_shape=None, crop_is_random=False,
                              noise_scheduler_type="DDIM", num_train_timesteps=100, num_inference_steps=20,
                              do_mask_loss_for_padding=True, clip_sample=False, drop_n_last_frames=0)
        net = DiffusionPolicy(cfg, dataset_stats=stats)
        check(cfg.prediction_type == "epsilon" and not cfg.use_separate_rgb_encoder_per_camera and
              cfg.pretrained_backbone_weights is None, "DP baseline configuration drift")
    check(tuple(cfg.image_features) == KEYS, "camera order")
    check(sha(inspect.getfile(type(net))) == IMPLEMENTATION[arm], "unexpected LeRobot release")
    return net.to(device)


def from_noise(model, cond, noise):
    """LeRobot conditional_sample after its initial randn. DDIM default eta=0.

    Only used for replayable FR3 validation draws. Preflight compares all
    outputs to the unmodified sampler given its exact initial sample.
    """
    check(noise.shape == (len(cond), H, 8) and noise.dtype == torch.float32 and noise.device == cond.device,
          "invalid validation draw")
    x = noise
    model.noise_scheduler.set_timesteps(model.num_inference_steps)
    for t in model.noise_scheduler.timesteps:
        times = torch.full(x.shape[:1], t, dtype=torch.long, device=x.device)
        eps = model.unet(x, times, global_cond=cond)
        x = model.noise_scheduler.step(eps, t, x).prev_sample
    return x


@torch.inference_mode()
def block(net, arm, data, noise=None):
    """All 16 raw outputs. UniVTAC alone slices [0:8] ACT or [1:9] DP downstream."""
    net.eval()
    keys = net.normalize_inputs({k: data[k] for k in ("observation.state", *KEYS)})
    views = [keys[k] for k in KEYS]
    if arm == "act":
        check(noise is None and views[0].ndim == 4, "ACT requires the present frame only")
        keys["observation.images"] = views
        # No action key, hence the native deterministic zero latent.
        u = net.model(keys)[0]
    else:
        check(arm == "diffusion" and views[0].ndim == 5 and views[0].shape[1] == 2, "DP history")
        keys["observation.images"] = torch.stack(views, dim=-4)
        cond = net.diffusion._prepare_global_conditioning(keys)
        u = (net.diffusion.conditional_sample(len(cond), global_cond=cond)
             if noise is None else from_noise(net.diffusion, cond, noise))
    check(u.shape == (len(views[0]), H, 8), "full action block")
    return net.unnormalize_outputs({"action": u})["action"]


def load_weights(folder, device):
    from safetensors.torch import load_model
    meta = read(folder / "manifest.json")
    arm, cfg = meta["policy"], meta["config"]
    check(arm in ARMS and meta["config_sha256"] == digest(cfg) and cfg["keys"] == list(KEYS)
          and meta["shared"] == source_hashes() and meta["lerobot"] == IMPLEMENTATION[arm]
          and cfg["batch"] == BATCH and cfg["steps"] == STEPS and cfg["horizon"] == H,
          "checkpoint configuration or runtime mismatch")
    net = build(arm, device=device)
    load_model(net, str(folder / "model.safetensors"), strict=True)
    check(sum(p.numel() for p in net.parameters()) == meta["params"], "parameter count")
    return net.eval()


def reload_model(folder, device="cuda"):
    folder = Path(folder)
    stamp = read(folder / "completed.json")
    check(stamp["steps"] == STEPS and {"model.safetensors", "manifest.json", "config.json",
          "progress.jsonl", "val.npz", "eval_val.json"} <= stamp["sha256"].keys(), "incomplete checkpoint")
    for name, value in stamp["sha256"].items():
        check(Path(name).name == name and sha(folder / name) == value, f"invalid artifact {name}")
    return load_weights(folder, device)
