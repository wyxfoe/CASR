"""Training-split statistics and the policy's raw input/output transforms."""

import numpy as np
import torch
from torch import nn

RAW_PROPRIO_DIM = 15
PROPRIO_DIM = RAW_PROPRIO_DIM + 1
ACTION_DIM = 8
STD_FLOOR = 1e-3
YAW_INDEX = 8 + 3  # state[8], pose[6], grip[1]


def proprio_features(raw):
    if raw.shape[-1] != RAW_PROPRIO_DIM:
        raise ValueError(f"Expected {RAW_PROPRIO_DIM} raw proprio channels, got {raw.shape[-1]}")
    yaw = raw[..., YAW_INDEX:YAW_INDEX + 1]
    return torch.cat((raw[..., :YAW_INDEX], yaw.sin(), yaw.cos(), raw[..., YAW_INDEX + 1:]), dim=-1)


def fit_normalization(dataset):
    """Compute population moments over each training frame once, using no image data."""
    train, _, _ = dataset.episode_splits()
    width = PROPRIO_DIM + ACTION_DIM
    total = np.zeros(width, dtype=np.float64)
    squared = np.zeros_like(total)
    count = 0
    for episode in train:
        with np.load(dataset.files[episode], allow_pickle=False) as data:
            raw = np.column_stack((data["state"], data["pose"], data["grip"]))
            proprio = proprio_features(torch.from_numpy(raw).to(torch.float64)).numpy()
            values = np.column_stack((proprio, data["action"]))
        total += values.sum(axis=0)
        squared += np.square(values).sum(axis=0)
        count += len(values)
    if count == 0:
        raise ValueError("Cannot fit normalization without training frames")
    mean = total / count
    std = np.sqrt(np.maximum(squared / count - mean ** 2, STD_FLOOR ** 2))
    return {
        "proprio_mean": torch.from_numpy(mean[:PROPRIO_DIM].astype(np.float32)),
        "proprio_std": torch.from_numpy(std[:PROPRIO_DIM].astype(np.float32)),
        "action_mean": torch.from_numpy(mean[PROPRIO_DIM:].astype(np.float32)),
        "action_std": torch.from_numpy(std[PROPRIO_DIM:].astype(np.float32)),
    }


class PolicyNormalization(nn.Module):
    def __init__(self, stats):
        super().__init__()
        for group, width in (("proprio", PROPRIO_DIM), ("action", ACTION_DIM)):
            for moment in ("mean", "std"):
                key = f"{group}_{moment}"
                value = stats.get(key)
                if not isinstance(value, torch.Tensor) or value.shape != (width,) or not value.isfinite().all():
                    raise ValueError(f"Invalid policy normalization statistic: {key}")
                if moment == "std" and (value < STD_FLOOR).any():
                    raise ValueError(f"Policy normalization statistic {key} is below the std floor")
                # Stored at the checkpoint's top-level `norm` key.
                self.register_buffer(key, value.to(torch.float32), persistent=False)

    def proprio(self, raw):
        return (proprio_features(raw) - self.proprio_mean) / self.proprio_std

    def action(self, raw):
        return (raw - self.action_mean) / self.action_std

    def raw_action(self, normalized):
        return normalized * self.action_std + self.action_mean
